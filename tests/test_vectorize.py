"""Unit tests for raster-to-vector polygonisation: CRS, area, topology validity."""

from __future__ import annotations

import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from agrigeo.config import load_settings
from agrigeo.parcels_osm import generate_synthetic_parcels
from agrigeo.vectorize import polygonize_mask

TRANSFORM = from_origin(0.0, 50.0, 10.0, 10.0)  # 10 m pixels, north-up
CRS = "EPSG:32643"


def _block_mask(rows: int, cols: int, r0: int, c0: int, size: int) -> np.ndarray:
    mask = np.zeros((rows, cols), dtype=bool)
    mask[r0 : r0 + size, c0 : c0 + size] = True
    return mask


def test_single_block_area_and_crs():
    mask = _block_mask(5, 5, 1, 1, 2)  # 2x2 pixels -> 20 m x 20 m = 400 m²
    gdf = polygonize_mask(mask, TRANSFORM, CRS, min_area_m2=0.0)
    assert len(gdf) == 1
    assert gdf.crs.to_epsg() == 32643
    assert gdf["area_m2"].iloc[0] == pytest.approx(400.0, abs=1e-6)
    assert gdf["area_ha"].iloc[0] == pytest.approx(0.04, abs=1e-9)


def test_area_filter_drops_small_patches():
    mask = _block_mask(5, 5, 1, 1, 2)  # 400 m²
    gdf = polygonize_mask(mask, TRANSFORM, CRS, min_area_m2=500.0)
    assert len(gdf) == 0


def test_geometries_are_valid_and_polygonal():
    mask = _block_mask(6, 6, 0, 0, 3)
    mask[4, 4] = True  # isolated pixel -> its own geometry
    gdf = polygonize_mask(mask, TRANSFORM, CRS, min_area_m2=0.0)
    assert len(gdf) >= 2
    assert gdf.geometry.is_valid.all()
    assert set(gdf.geometry.geom_type).issubset({"Polygon", "MultiPolygon"})


def test_simplify_keeps_valid_topology():
    mask = _block_mask(10, 10, 1, 1, 6)
    gdf = polygonize_mask(mask, TRANSFORM, CRS, min_area_m2=0.0, simplify_tolerance_m=5.0)
    assert len(gdf) == 1
    assert gdf.geometry.is_valid.all()


def test_empty_mask_returns_empty_frame():
    gdf = polygonize_mask(np.zeros((4, 4), dtype=bool), TRANSFORM, CRS)
    assert len(gdf) == 0
    assert gdf.crs.to_epsg() == 32643


def test_synthetic_parcels_valid_and_sized():
    settings = load_settings()
    parcels = generate_synthetic_parcels(settings, box(0, 0, 3000, 2000))
    assert len(parcels) > 0
    assert parcels.crs.to_epsg() == 32643
    assert parcels.geometry.is_valid.all()
    assert (parcels["area_hectares"] >= settings.parcels.min_area_ha - 1e-9).all()
    assert (parcels["area_hectares"] <= settings.parcels.max_area_ha + 1e-9).all()
    assert set(parcels["crop_type"]).issubset(set(settings.parcels.crop_mix))
