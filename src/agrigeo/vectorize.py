"""Step 4 (part B) - Raster-to-vector polygonisation.

Turns predicted crop-stress raster clusters into clean, OGC-valid,
metric (EPSG:32643) polygons and writes GeoParquet.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes
from shapely.geometry import shape
from shapely.validation import make_valid

from .config import Settings
from .spectral_indices import CLASS_NAMES

STRESS_CLASS = 2


def polygonize_mask(
    mask: np.ndarray,
    transform,
    crs,
    *,
    min_area_m2: float = 0.0,
    simplify_tolerance_m: float = 0.0,
    connectivity: int = 8,
) -> gpd.GeoDataFrame:
    """Polygonise a boolean mask into valid, area-filtered, simplified polygons.

    The CRS is expected to be metric (metres) so that ``geom.area`` is m².
    """
    mask = np.asarray(mask).astype(np.uint8)
    geometries: list = []
    for geom, value in shapes(
        mask, mask=mask.astype(bool), transform=transform, connectivity=connectivity
    ):
        if int(value) != 1:
            continue
        polygon = shape(geom)
        if not polygon.is_valid:
            polygon = make_valid(polygon)
        polygon = _largest_polygonal(polygon)
        if polygon is None or polygon.is_empty:
            continue
        if simplify_tolerance_m > 0:
            polygon = polygon.simplify(simplify_tolerance_m, preserve_topology=True)
            if not polygon.is_valid:
                polygon = make_valid(polygon)
        if polygon.area < min_area_m2:
            continue
        geometries.append(polygon)

    gdf = gpd.GeoDataFrame({"geometry": geometries}, crs=crs)
    if len(gdf):
        gdf["area_m2"] = gdf.geometry.area.round(3)
        gdf["area_ha"] = (gdf["area_m2"] / 10_000.0).round(4)
    else:
        gdf["area_m2"] = []
        gdf["area_ha"] = []
    return gdf


def _largest_polygonal(geom):
    """Keep only the polygonal part of a (possibly mixed) geometry."""
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon")]
        if not polys:
            return None
        from shapely.ops import unary_union

        return unary_union(polys)
    return None


def vectorize_stress(
    settings: Settings,
    raster_path: str | Path | None = None,
    *,
    write: bool = True,
) -> gpd.GeoDataFrame:
    """Vectorise the stress class of the predicted raster into stress zones."""
    raster_path = (
        Path(raster_path)
        if raster_path
        else (settings.paths.processed_dir / "predicted_classes.tif")
    )
    if not raster_path.exists():
        raise FileNotFoundError(
            f"predicted class raster not found: {raster_path}; run `python -m agrigeo.cli train` first"
        )

    with rasterio.open(raster_path) as src:
        classes = src.read(1)
        nodata = src.nodata
        transform, crs = src.transform, src.crs
        pixel_area = abs(transform.a * transform.e)

    mask = classes == STRESS_CLASS
    if nodata is not None:
        mask &= classes != nodata

    min_area_m2 = settings.vectorize.min_patch_pixels * pixel_area
    zones = polygonize_mask(
        mask,
        transform,
        crs,
        min_area_m2=min_area_m2,
        simplify_tolerance_m=settings.vectorize.simplify_tolerance_m,
        connectivity=8,
    )
    zones["class"] = STRESS_CLASS
    zones["class_name"] = CLASS_NAMES[STRESS_CLASS]
    zones["zone_id"] = [f"STZ-{i:05d}" for i in range(1, len(zones) + 1)]
    zones["district"] = "Ludhiana"
    zones = zones[["zone_id", "class", "class_name", "area_m2", "area_ha", "district", "geometry"]]

    if write:
        out_path = settings.paths.processed_dir / "stress_zones.parquet"
        zones.to_parquet(out_path, index=False)
        report = {
            "status": "ok",
            "skipped_reason": None,
            "raster_path": str(raster_path),
            "stress_zones_path": str(out_path),
            "zones_count": int(len(zones)),
            "total_stress_area_ha": round(float(zones["area_ha"].sum()), 4) if len(zones) else 0.0,
            "mean_zone_area_ha": round(float(zones["area_ha"].mean()), 4) if len(zones) else 0.0,
            "min_patch_pixels": settings.vectorize.min_patch_pixels,
            "min_area_m2": round(min_area_m2, 3),
            "pixel_area_m2": round(pixel_area, 4),
            "simplify_tolerance_m": settings.vectorize.simplify_tolerance_m,
            "crs": str(crs),
        }
        (settings.paths.reports_dir / "vectorize_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
    return zones
