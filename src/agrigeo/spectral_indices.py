"""Spectral vegetation indices and reproducible weak-supervision labelling.

The functions here operate on plain NumPy arrays (or anything that coerces to
one) so they can be unit-tested in milliseconds without touching rasterio.
Callers are responsible for converting masked / nodata pixels to ``NaN`` before
(or via) the ``mask`` argument.
"""

from __future__ import annotations

import numpy as np

from .config import Thresholds

__all__ = [
    "CLASS_NAMES",
    "NODATA_LABEL",
    "ndvi",
    "ndwi",
    "msavi2",
    "weak_supervision_labels",
    "valid_mask",
    "label_distribution",
]

# Weak-supervision class ids (uint8 raster)
NODATA_LABEL = 255
CLASS_NAMES: dict[int, str] = {
    0: "non_cropland",
    1: "healthy_vegetation",
    2: "stressed_crop",
}


def _as_float(*arrays: np.ndarray) -> list[np.ndarray]:
    return [np.asarray(a, dtype=np.float32) for a in arrays]


def _ratio(numerator: np.ndarray, denominator: np.ndarray, eps: float) -> np.ndarray:
    """Robust (a / (b + eps)) that yields NaN instead of inf/0-div reminders."""
    denom = denominator + eps
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.divide(numerator, denom)
    # Where the *raw* denominator is ~0 the result is meaningless -> NaN.
    out = np.where(np.abs(denominator) <= eps, np.nan, out).astype(np.float32)
    return out


def ndvi(nir: np.ndarray, red: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalised Difference Vegetation Index: (NIR - Red) / (NIR + Red + eps)."""
    nir_f, red_f = _as_float(nir, red)
    return _ratio(nir_f - red_f, nir_f + red_f, eps)


def ndwi(nir: np.ndarray, swir1: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Gao (1996) Normalised Difference Water Index: (NIR - SWIR1) / (NIR + SWIR1 + eps).

    A strongly negative value over vegetation indicates moisture stress.
    """
    nir_f, swir_f = _as_float(nir, swir1)
    return _ratio(nir_f - swir_f, nir_f + swir_f, eps)


def msavi2(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    """Modified Soil-Adjusted Vegetation Index (MSAVI2).

    MSAVI2 = (2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red))) / 2
    Reduces the soil background influence at low vegetation cover.
    """
    nir_f, red_f = _as_float(nir, red)
    term = (2.0 * nir_f + 1.0) ** 2 - 8.0 * (nir_f - red_f)
    with np.errstate(invalid="ignore"):
        root = np.sqrt(np.where(term < 0, np.nan, term))
    out = (2.0 * nir_f + 1.0 - root) / 2.0
    return out.astype(np.float32)


def valid_mask(*arrays: np.ndarray, extra: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask that is True where every array is finite (and ``extra``)."""
    mask: np.ndarray | None = None
    for array in arrays:
        finite = np.isfinite(np.asarray(array, dtype=np.float32))
        mask = finite if mask is None else (mask & finite)
    if mask is None:
        raise ValueError("valid_mask requires at least one array")
    if extra is not None:
        mask = mask & np.asarray(extra, dtype=bool)
    return mask


def weak_supervision_labels(
    ndvi_arr: np.ndarray,
    ndwi_arr: np.ndarray,
    thresholds: Thresholds,
    *,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Deterministic, reproducible labels derived purely from index thresholds.

    +-----+---------------------------------------------------------------+
    | 0   | Non-cropland / built-up / water: ``NDVI < ndvi_built_min``    |
    | 1   | Healthy vegetation: ``NDVI >= ndvi_healthy_min and NDWI >= 0``|
    | 2   | Stressed crop: ``(ndvi_built_min <= NDVI < ndvi_healthy_min)``|
    |     | or ``(NDVI >= ndvi_stress_min and NDWI < ndwi_stress_max)``   |
    +-----+---------------------------------------------------------------+

    Pixels that fall in none of the buckets (or are masked/NaN) become
    :data:`NODATA_LABEL` (255) and are ignored downstream.
    """
    ndvi_arr = np.asarray(ndvi_arr, dtype=np.float32)
    ndwi_arr = np.asarray(ndwi_arr, dtype=np.float32)
    valid = valid_mask(ndvi_arr, ndwi_arr, extra=mask)

    labels = np.full(ndvi_arr.shape, NODATA_LABEL, dtype=np.uint8)

    c0 = valid & (ndvi_arr < thresholds.ndvi_built_min)
    labels[c0] = 0

    c1 = (
        valid
        & (ndvi_arr >= thresholds.ndvi_healthy_min)
        & (ndwi_arr >= thresholds.ndwi_healthy_min)
    )
    labels[c1] = 1

    c2 = valid & (
        ((ndvi_arr >= thresholds.ndvi_built_min) & (ndvi_arr < thresholds.ndvi_healthy_min))
        | ((ndvi_arr >= thresholds.ndvi_stress_min) & (ndwi_arr < thresholds.ndwi_stress_max))
    )
    # class 2 only where the higher-priority buckets did not already claim the pixel
    labels[c2 & ~c0 & ~c1] = 2

    labels[~valid] = NODATA_LABEL
    return labels


def label_distribution(labels: np.ndarray) -> dict[str, int]:
    """Count of each weak-supervision class (excluding nodata)."""
    labels = np.asarray(labels)
    counts = {name: int(np.count_nonzero(labels == code)) for code, name in CLASS_NAMES.items()}
    counts["nodata"] = int(np.count_nonzero(labels == NODATA_LABEL))
    return counts
