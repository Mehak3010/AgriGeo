"""Step 2/3 - Spectral indices, weak labels, and lightweight model training.

Two models are trained and compared on **CPU in under ~3 minutes**:

1. a scikit-learn Random Forest baseline, and
2. a lightweight 2D spectral-spatial CNN (3 conv blocks + batch norm).

To avoid spatial autocorrelation leakage the AoI is split *spatially*: the
**north half** trains, the **south half** tests. All metrics are honest — they
are written to ``reports/model_metrics.json`` only after actually running.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio

from .config import Settings
from .spectral_indices import NODATA_LABEL, msavi2, ndvi, ndwi, weak_supervision_labels

FEATURE_NAMES = ("red", "nir", "swir16", "ndvi", "ndwi")
N_CLASSES = 3
REFLECTANCE_SCALE = 10_000.0
PIXELS_PER_KM2 = 10_000  # (1000 m / 10 m) ** 2


# --------------------------------------------------------------------------- #
# Raster loading & feature engineering
# --------------------------------------------------------------------------- #
def pick_scene_path(settings: Settings, path: str | Path | None = None) -> Path:
    """Return an explicit COG path or the most recent one in the cache."""
    if path is not None:
        return Path(path)
    candidates = sorted(settings.paths.scene_dir.glob("*.tif"))
    if not candidates:
        raise FileNotFoundError(
            "no ingested scenes found; run `python -m agrigeo.cli ingest` first"
        )
    return candidates[-1]


@dataclass
class SceneStack:
    features: np.ndarray  # (C, H, W) float32
    labels: np.ndarray  # (H, W) uint8 weak-supervision labels
    valid: np.ndarray  # (H, W) bool
    transform: object
    crs: object
    height: int
    width: int


def load_feature_stack(settings: Settings, path: str | Path | None = None) -> SceneStack:
    """Load a COG and derive the 5-channel feature stack + weak labels."""
    scene_path = pick_scene_path(settings, path)
    with rasterio.open(scene_path) as src:
        red = src.read(1).astype(np.float32)
        nir = src.read(2).astype(np.float32)
        swir = src.read(3).astype(np.float32)
        valid = src.read(5).astype(bool) if src.count >= 5 else np.isfinite(red)
        transform, crs, height, width = src.transform, src.crs, src.height, src.width

    eps = settings.thresholds.eps
    ndvi_arr = ndvi(nir, red, eps)
    ndwi_arr = ndwi(nir, swir, eps)
    valid = valid & np.isfinite(ndvi_arr) & np.isfinite(ndwi_arr)
    labels = weak_supervision_labels(ndvi_arr, ndwi_arr, settings.thresholds, mask=valid)

    features = np.stack(
        [
            red / REFLECTANCE_SCALE,
            nir / REFLECTANCE_SCALE,
            swir / REFLECTANCE_SCALE,
            ndvi_arr,
            ndwi_arr,
        ],
        axis=0,
    ).astype(np.float32)
    features = np.nan_to_num(features, nan=0.0)

    return SceneStack(features, labels, valid, transform, crs, height, width)


def write_indices_raster(settings: Settings, scene_path: str | Path | None = None) -> Path:
    """Compute NDVI / NDWI / MSAVI2 + weak labels and persist them as a COG."""
    scene_path = pick_scene_path(settings, scene_path)
    with rasterio.open(scene_path) as src:
        red = src.read(1).astype(np.float32)
        nir = src.read(2).astype(np.float32)
        swir = src.read(3).astype(np.float32)
        valid = src.read(5).astype(bool) if src.count >= 5 else np.isfinite(red)
        transform, crs, height, width = src.transform, src.crs, src.height, src.width

    eps = settings.thresholds.eps
    ndvi_arr = ndvi(nir, red, eps)
    ndwi_arr = ndwi(nir, swir, eps)
    msavi2_arr = msavi2(nir, red)
    valid = valid & np.isfinite(ndvi_arr) & np.isfinite(ndwi_arr)
    labels = weak_supervision_labels(ndvi_arr, ndwi_arr, settings.thresholds, mask=valid)

    nan = np.full((height, width), np.nan, np.float32)
    bands = [
        np.where(valid, ndvi_arr, nan),
        np.where(valid, ndwi_arr, nan),
        np.where(valid, msavi2_arr, nan),
        np.where(valid, labels, NODATA_LABEL).astype(np.float32),
    ]
    names = ["ndvi", "ndwi", "msavi2", "weak_label"]
    out_path = settings.paths.processed_dir / "indices.tif"
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=len(bands),
        dtype="float32",
        nodata=np.nan,
        crs=crs,
        transform=transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        predictor=2,
    ) as dst:
        for index, (array, name) in enumerate(zip(bands, names, strict=True), start=1):
            dst.write(array, index)
            dst.set_band_description(index, name)
    return out_path


def extract_patches(
    stack: SceneStack, patch_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Non-overlapping patch extraction.

    Returns ``(X, y, rows, cols)`` where ``X`` is ``(N, C, P, P)``, ``y`` the
    centre-pixel label, and ``rows``/``cols`` the patch-centre pixel indices
    (used for the north/south block split). Patches containing any nodata pixel
    are dropped.
    """
    c, h, w = stack.features.shape
    n_rows, n_cols = h // patch_size, w // patch_size
    half = patch_size // 2

    patches, labels, rows, cols = [], [], [], []
    for i in range(n_rows):
        for j in range(n_cols):
            r0, c0 = i * patch_size, j * patch_size
            centre = (r0 + half, c0 + half)
            if not stack.valid[centre] or stack.labels[centre] == NODATA_LABEL:
                continue
            block_valid = stack.valid[r0 : r0 + patch_size, c0 : c0 + patch_size]
            if not block_valid.all():
                continue
            patches.append(stack.features[:, r0 : r0 + patch_size, c0 : c0 + patch_size])
            labels.append(int(stack.labels[centre]))
            rows.append(centre[0])
            cols.append(centre[1])

    if not patches:
        raise ValueError("no valid patches could be extracted from the scene")
    return (
        np.stack(patches).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
    )


def spatial_block_split(
    rows: np.ndarray, height: int, north_fraction: float
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean train/test masks: north (top) rows train, south (bottom) test."""
    boundary = height * north_fraction
    train = rows < boundary
    test = ~train
    if not train.any() or not test.any():  # guard tiny AoIs
        order = np.argsort(rows)
        cut = max(1, int(len(rows) * north_fraction))
        train = np.zeros(len(rows), dtype=bool)
        test = np.zeros(len(rows), dtype=bool)
        train[order[:cut]] = True
        test[order[cut:]] = True
    return train, test


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Macro precision/recall/F1 + mean IoU over the classes actually present."""
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    labels = list(range(N_CLASSES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    ious = {}
    for k in labels:
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        union = tp + fp + fn
        ious[k] = float(tp / union) if union > 0 else None
    present = [v for v in ious.values() if v is not None]
    return {
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "mean_iou": float(np.mean(present)) if present else 0.0,
        "per_class_iou": {str(k): v for k, v in ious.items()},
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y_true)),
        "class_support": {str(k): int((y_true == k).sum()) for k in labels},
    }


def _latency_ms_per_km2(total_ms: float, n_patches: int, patch_size: int) -> float:
    n_pixels = max(1, n_patches) * patch_size * patch_size
    return float(total_ms / n_pixels * PIXELS_PER_KM2)


# --------------------------------------------------------------------------- #
# Random Forest baseline
# --------------------------------------------------------------------------- #
def train_random_forest(settings: Settings, X_train, y_train, X_test, y_test) -> dict:
    from sklearn.ensemble import RandomForestClassifier

    flat_train = X_train.reshape(len(X_train), -1)
    flat_test = X_test.reshape(len(X_test), -1)
    model = RandomForestClassifier(
        n_estimators=settings.model.rf_estimators,
        max_depth=settings.model.rf_max_depth,
        random_state=settings.model.seed,
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    model.fit(flat_train, y_train)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_pred = model.predict(flat_test)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    metrics = classification_metrics(y_test, y_pred)
    metrics["train_seconds"] = round(train_s, 3)
    metrics["inference_ms_per_km2"] = round(
        _latency_ms_per_km2(infer_ms, len(flat_test), settings.model.patch_size), 3
    )
    return {"model": model, "metrics": metrics}


# --------------------------------------------------------------------------- #
# Lightweight spectral-spatial CNN
# --------------------------------------------------------------------------- #
def _build_cnn(in_channels: int = len(FEATURE_NAMES), n_classes: int = N_CLASSES):
    import torch.nn as nn

    def block(cin: int, cout: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(in_channels, 16),
        block(16, 32),
        block(32, 64),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, n_classes),
    )


def train_cnn(settings: Settings, X_train, y_train, X_test, y_test) -> dict:
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(settings.model.seed)
    model = _build_cnn()

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(train_ds, batch_size=settings.model.cnn_batch_size, shuffle=True)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings.model.cnn_lr)
    criterion = torch.nn.CrossEntropyLoss()

    history = []
    t0 = time.perf_counter()
    model.train()
    for _epoch in range(settings.model.cnn_epochs):
        epoch_loss, seen = 0.0, 0
        for xb, yb in loader:
            optimiser.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * len(xb)
            seen += len(xb)
        history.append(round(epoch_loss / max(1, seen), 5))
    train_s = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X_test)
        t0 = time.perf_counter()
        logits = model(xb)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        y_pred = logits.argmax(dim=1).numpy()

    metrics = classification_metrics(y_test, y_pred)
    metrics["train_seconds"] = round(train_s, 3)
    metrics["epoch_loss_history"] = history
    metrics["inference_ms_per_km2"] = round(
        _latency_ms_per_km2(infer_ms, len(X_test), settings.model.patch_size), 3
    )
    return {"model": model, "metrics": metrics}


# --------------------------------------------------------------------------- #
# Full-raster inference (feeds Step 4 vectorisation)
# --------------------------------------------------------------------------- #
def predict_full_raster(settings: Settings, model, stack: SceneStack | None = None) -> Path:
    """Slide the trained CNN over the whole scene and write a class raster."""
    import torch

    stack = stack or load_feature_stack(settings)
    patch_size = settings.model.patch_size
    c, h, w = stack.features.shape
    pad_h = (-h) % patch_size
    pad_w = (-w) % patch_size
    padded = np.pad(stack.features, ((0, 0), (0, pad_h), (0, pad_w)), mode="edge")

    ph, pw = padded.shape[1], padded.shape[2]
    n_rows, n_cols = ph // patch_size, pw // patch_size
    tiles = np.empty((n_rows * n_cols, c, patch_size, patch_size), dtype=np.float32)
    idx = 0
    for i in range(n_rows):
        for j in range(n_cols):
            r0, c0 = i * patch_size, j * patch_size
            tiles[idx] = padded[:, r0 : r0 + patch_size, c0 : c0 + patch_size]
            idx += 1

    model.eval()
    predictions = np.empty(n_rows * n_cols, dtype=np.uint8)
    with torch.no_grad():
        for start in range(0, len(tiles), 1024):
            chunk = torch.from_numpy(tiles[start : start + 1024])
            predictions[start : start + len(chunk)] = (
                model(chunk).argmax(dim=1).numpy().astype(np.uint8)
            )

    mosaic = predictions.reshape(n_rows, n_cols)
    mosaic = np.repeat(np.repeat(mosaic, patch_size, axis=0), patch_size, axis=1)
    mosaic = mosaic[:h, :w]
    mosaic = np.where(stack.valid, mosaic, NODATA_LABEL).astype(np.uint8)

    out_path = settings.paths.processed_dir / "predicted_classes.tif"
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="uint8",
        nodata=NODATA_LABEL,
        crs=stack.crs,
        transform=stack.transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    ) as dst:
        dst.write(mosaic, 1)
        dst.set_band_description(1, "predicted_class")
    return out_path


def save_cnn(model, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_cnn(path: Path):
    import torch

    model = _build_cnn()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run_training(settings: Settings, scene_path: str | Path | None = None) -> dict:
    """Extract patches, train both models, evaluate, and write the metrics report."""
    report_path = settings.paths.reports_dir / "model_metrics.json"

    try:
        stack = load_feature_stack(settings, scene_path)
    except FileNotFoundError as exc:
        report = {"status": "skipped", "skipped_reason": str(exc), "models": {}}
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    X, y, rows, _ = extract_patches(stack, settings.model.patch_size)
    train_mask, test_mask = spatial_block_split(
        rows, stack.height, settings.model.train_fraction_north
    )
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    rf = train_random_forest(settings, X_train, y_train, X_test, y_test)
    cnn = train_cnn(settings, X_train, y_train, X_test, y_test)

    model_path = settings.paths.processed_dir / "spectral_cnn.pt"
    save_cnn(cnn["model"], model_path)

    report = {
        "status": "ok",
        "skipped_reason": None,
        "scene_path": str(pick_scene_path(settings, scene_path)),
        "feature_names": list(FEATURE_NAMES),
        "patch_size": settings.model.patch_size,
        "split": {
            "strategy": "spatial_block_north_south",
            "train_fraction_north": settings.model.train_fraction_north,
            "train_samples": int(train_mask.sum()),
            "test_samples": int(test_mask.sum()),
            "train_class_support": {str(k): int((y_train == k).sum()) for k in range(N_CLASSES)},
            "test_class_support": {str(k): int((y_test == k).sum()) for k in range(N_CLASSES)},
        },
        "models": {
            "random_forest": rf["metrics"],
            "spectral_cnn": cnn["metrics"],
        },
        "cnn_checkpoint": str(model_path),
        "device": "cpu",
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)

    if report["split"]["test_samples"] > 0:
        predict_full_raster(settings, cnn["model"], stack)
    return report
