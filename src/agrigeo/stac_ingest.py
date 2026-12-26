"""Step 1 - STAC satellite ingestion.

Queries the free, key-less Earth Search STAC catalogue (AWS Element 84) for
Sentinel-2 L2A scenes over the configured area of interest, reads *only* the
AoI window over HTTP range requests (never the full ~1 GB scene), masks clouds
and shadows with the Scene Classification Layer, reprojects to metric UTM
(EPSG:32643) at 10 m, and writes Cloud-Optimised GeoTIFFs.

No API keys. No accounts. No credit card. Just HTTPS.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds
from rasterio.windows import Window, from_bounds

from .config import Settings
from .spectral_indices import NODATA_LABEL

# GDAL tuning: read windowed COG tiles over HTTP without listing the S3 bucket.
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF,.tiff",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "50000000",
}

REFLECTANCE_BANDS = ("red", "nir", "swir16")
BAND_ORDER = ("red", "nir", "swir16", "scl", "valid")


@dataclass(frozen=True)
class GridSpec:
    """Aligned target grid (metric CRS, fixed resolution) for the AoI window."""

    transform: Affine
    width: int
    height: int
    crs: str

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        left, top = self.transform.c, self.transform.f
        right = left + self.width * self.transform.a
        bottom = top + self.height * self.transform.e
        return (left, bottom, right, top)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height, self.width)

    @property
    def pixel_count(self) -> int:
        return self.width * self.height


def build_target_grid(settings: Settings) -> GridSpec:
    """Reproject the WGS84 AoI bbox into the metric working CRS and snap a grid."""
    transformer = Transformer.from_crs("EPSG:4326", settings.crs, always_xy=True)
    minx, miny, maxx, maxy = transformer.transform_bounds(*settings.bbox, densify_pts=21)
    res = float(settings.resolution_m)
    width = int(np.ceil((maxx - minx) / res))
    height = int(np.ceil((maxy - miny) / res))
    return GridSpec(
        transform=from_origin(minx, maxy, res, res), width=width, height=height, crs=settings.crs
    )


def search_scenes(settings: Settings, *, limit: int = 10, max_cloud_cover: float | None = None):
    """Search the STAC catalogue. Returns a list of pystac Items (best-first)."""
    from pystac_client import Client

    cloud = settings.max_cloud_cover if max_cloud_cover is None else max_cloud_cover
    client = Client.open(settings.stac.url)
    search = client.search(
        collections=[settings.stac.collection],
        bbox=list(settings.bbox),
        datetime=settings.time_range,
        query={"eo:cloud_cover": {"lt": cloud}},
        limit=limit,
    )
    items = list(search.items())
    items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100.0))
    return items


def read_band_to_grid(
    href: str,
    grid: GridSpec,
    *,
    resampling: Resampling = Resampling.bilinear,
    src_nodata: float | None = 0.0,
) -> np.ndarray:
    """Read only the AoI window of one band and reproject it onto ``grid``.

    Non-finite / nodata output pixels are ``NaN``.
    """
    with rasterio.Env(**GDAL_ENV), rasterio.open(href) as src:
        src_crs = src.crs
        if src_crs is None:
            raise ValueError(f"source raster has no CRS: {href}")

        # Target grid bounds expressed in the *source* CRS, then snapped to pixels.
        src_bounds = transform_bounds(grid.crs, src_crs, *grid.bounds, densify_pts=21)
        window = (
            from_bounds(*src_bounds, transform=src.transform)
            .round_offsets()
            .round_lengths()
            .intersection(Window(0, 0, src.width, src.height))
        )
        masked = src.read(1, window=window, boundless=True, masked=True)
        source = np.ma.filled(masked, 0.0).astype(np.float32)
        win_transform = src.window_transform(window)

        destination = np.full(grid.shape, np.nan, dtype=np.float32)
        reproject(
            source=source,
            destination=destination,
            src_transform=win_transform,
            src_crs=src_crs,
            src_nodata=src_nodata,
            dst_transform=grid.transform,
            dst_crs=grid.crs,
            dst_nodata=np.nan,
            resampling=resampling,
        )
    return destination


def _valid_data_mask(bands: dict[str, np.ndarray], scl_mask_codes: list[int]) -> np.ndarray:
    """True where every reflectance band is finite and SCL is not masked."""
    valid = np.ones(next(iter(bands.values())).shape, dtype=bool)
    for name in REFLECTANCE_BANDS:
        valid &= np.isfinite(bands[name])
    if "scl" in bands:
        scl = bands["scl"]
        masked = np.zeros(scl.shape, dtype=bool)
        for code in scl_mask_codes:
            masked |= np.isclose(scl, float(code))
        valid &= ~masked
    return valid


def _apply_mask(bands: dict[str, np.ndarray], valid: np.ndarray) -> None:
    for name in REFLECTANCE_BANDS:
        bands[name] = np.where(valid, bands[name], np.nan).astype(np.float32)


def process_scene(settings: Settings, item, *, overwrite: bool = False) -> dict:
    """Ingest one STAC item into a masked, multi-band COG. Returns a report dict."""
    grid = build_target_grid(settings)
    scene_id = item.id
    out_path = settings.paths.scene_dir / f"{scene_id}.tif"

    bands: dict[str, np.ndarray] = {}
    for name in REFLECTANCE_BANDS:
        bands[name] = read_band_to_grid(item.assets[settings.stac.assets[name]].href, grid)

    scl_key = settings.stac.assets.get("scl", "scl")
    if scl_key in item.assets:
        bands["scl"] = read_band_to_grid(
            item.assets[scl_key].href, grid, resampling=Resampling.nearest, src_nodata=0.0
        )

    valid = _valid_data_mask(bands, settings.scl_mask_codes)
    _apply_mask(bands, valid)

    arrays = [bands[name] for name in REFLECTANCE_BANDS]
    scl_out = np.where(
        np.isfinite(bands.get("scl", np.full(grid.shape, np.nan))),
        bands.get("scl", np.full(grid.shape, np.nan)),
        NODATA_LABEL,
    )
    arrays.append(scl_out.astype(np.float32))
    arrays.append(valid.astype(np.float32))

    if not overwrite and out_path.exists():
        wrote = False
    else:
        write_cog(out_path, arrays, grid, band_names=list(BAND_ORDER))
        wrote = True

    total = grid.pixel_count
    n_valid = int(np.count_nonzero(valid))
    report = {
        "scene_id": scene_id,
        "datetime": item.properties.get("datetime"),
        "cloud_cover": item.properties.get("eo:cloud_cover"),
        "cog_path": str(out_path),
        "crs": grid.crs,
        "resolution_m": settings.resolution_m,
        "grid_width": grid.width,
        "grid_height": grid.height,
        "pixels_total": total,
        "pixels_valid": n_valid,
        "pixels_masked": total - n_valid,
        "masked_fraction": round((total - n_valid) / total, 6) if total else 0.0,
        "bands": list(BAND_ORDER),
        "written": wrote,
    }
    return report


def write_cog(
    path: Path,
    arrays: list[np.ndarray],
    grid: GridSpec,
    *,
    band_names: list[str],
    resampling: Resampling = Resampling.average,
) -> Path:
    """Write a tiled, compressed, overview-bearing GeoTIFF (COG profile)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": grid.height,
        "width": grid.width,
        "count": len(arrays),
        "dtype": "float32",
        "crs": grid.crs,
        "transform": grid.transform,
        "nodata": np.nan,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
    }
    with rasterio.open(path, "w", **profile) as dst:
        for index, array in enumerate(arrays, start=1):
            dst.write(array.astype(np.float32), index)
            dst.set_band_description(index, band_names[index - 1])
        dst.build_overviews([2, 4, 8, 16], resampling)
        dst.update_tags(ns="rio_overview", resampling=resampling.name)
    return path


def run_ingest(settings: Settings, *, max_scenes: int = 1, overwrite: bool = False) -> dict:
    """Search, ingest the least-cloudy scenes, and write an ingest report."""
    items = search_scenes(settings)
    selected = items[:max_scenes]
    reports = [process_scene(settings, item, overwrite=overwrite) for item in selected]

    summary = {
        "catalogue": settings.stac.url,
        "collection": settings.stac.collection,
        "aoi_bbox_wgs84": list(settings.bbox),
        "datetime": settings.time_range,
        "max_cloud_cover": settings.max_cloud_cover,
        "scenes_found": len(items),
        "scenes_ingested": len(reports),
        "scenes": reports,
    }
    report_path = settings.paths.reports_dir / "ingest_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["report_path"] = str(report_path)
    return summary
