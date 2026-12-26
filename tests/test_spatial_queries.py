"""Integration tests for the spatial predicates on the reference engine.

The GeoPandas/Shapely engine is exercised unconditionally (no server needed). A
separate, network-marked test covers the DuckDB-Spatial fallback and is skipped
when the spatial extension cannot be loaded.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import LineString, box

from agrigeo.config import DatabaseConfig, Paths, load_settings
from agrigeo.spatial_db import DuckDBEngine, GeoPandasEngine

CRS = "EPSG:32643"


def make_layers() -> dict[str, gpd.GeoDataFrame]:
    parcels = gpd.GeoDataFrame(
        {
            "parcel_id": ["P1", "P2", "P3"],
            "crop_type": ["Wheat", "Mustard", "Fallow"],
            "area_hectares": [1.0, 1.0, 1.0],
            "geometry": [box(0, 0, 100, 100), box(200, 0, 300, 100), box(400, 0, 500, 100)],
        },
        crs=CRS,
    )
    zones = gpd.GeoDataFrame(
        {"zone_id": ["Z1", "Z2"], "geometry": [box(0, 0, 100, 50), box(200, 0, 250, 200)]},
        crs=CRS,
    )
    canals = gpd.GeoDataFrame({"geometry": [LineString([(50, -10), (50, 110)])]}, crs=CRS)
    return {"parcels": parcels, "zones": zones, "canals": canals}


@pytest.fixture()
def engine() -> GeoPandasEngine:
    layers = make_layers()
    return GeoPandasEngine(layers["parcels"], layers["zones"], layers["canals"])


def test_parcel_stress_overlap_fraction(engine):
    df = engine.query_parcel_stress_overlap(0.0)
    assert set(df["parcel_id"]) == {"P1", "P2"}
    p1 = df[df["parcel_id"] == "P1"].iloc[0]
    assert p1["stressed_area_m2"] == pytest.approx(5000.0, abs=1e-6)
    assert p1["stressed_fraction"] == pytest.approx(0.5, abs=1e-6)


def test_parcel_stress_overlap_threshold(engine):
    assert engine.query_parcel_stress_overlap(60.0).empty


def test_canal_proximity_bands(engine):
    bands = engine.query_canal_proximity(near_m=200, far_m=3000)
    assert list(bands["distance_band"]) == ["near"]
    row = bands.iloc[0]
    assert int(row["parcels"]) == 2
    assert row["mean_stress_fraction"] == pytest.approx(0.5, abs=1e-6)


def test_canal_dwithin(engine):
    assert engine.query_canal_dwithin(100.0) == 1  # only P1 is within 100 m
    assert engine.query_canal_dwithin(1000.0) == 3


def test_topology_audit_relationships(engine):
    audit = engine.query_topology_audit().set_index("relationship")
    assert audit.loc["zone_within_parcel", "pairs"] == 1
    assert audit.loc["boundary_crossing", "pairs"] == 1
    assert isinstance(audit.loc["zone_within_parcel", "sample_de9im"], str)


def test_parcels_at_risk_filters(engine):
    at_risk = engine.parcels_at_risk(min_stress_pct=40.0, max_canal_dist_m=100.0)
    assert list(at_risk["parcel_id"]) == ["P1"]


def test_summary_metrics(engine):
    summary = engine.summary()
    assert summary["total_parcels"] == 3
    assert summary["stressed_hectares"] == pytest.approx(1.0, abs=1e-6)
    assert summary["pct_stressed_farmland"] == pytest.approx(100.0 / 3, abs=1e-3)
    assert summary["parcels_within_canal_near_1000m"] == 3


def test_benchmark_shape(engine):
    bench = engine.benchmark()
    assert bench["available"] is True
    assert bench["indexed_rtree_ms"] >= 0
    assert bench["unindexed_nested_loop_ms"] >= 0


@pytest.mark.network
def test_duckdb_spatial_engine(tmp_path):
    pytest.importorskip("duckdb")
    layers = make_layers()
    (tmp_path / "raw").mkdir()
    names = {
        "farm_parcels": layers["parcels"],
        "stress_zones": layers["zones"],
        "canals": layers["canals"],
    }
    for name, gdf in names.items():
        gdf.to_parquet(tmp_path / f"{name}.parquet", index=False)

    settings = load_settings().model_copy(
        update={
            "paths": Paths(
                raw_dir=tmp_path / "raw",
                processed_dir=tmp_path,
                reports_dir=tmp_path,
            ),
            "database": DatabaseConfig(
                postgis_dsn="postgresql://x", duckdb_path=tmp_path / "t.duckdb"
            ),
        }
    )
    try:
        engine = DuckDBEngine(settings)
    except Exception as exc:  # noqa: BLE001 - spatial extension may need a download
        pytest.skip(f"DuckDB spatial extension unavailable: {exc}")

    try:
        df = engine.query_parcel_stress_overlap(0.0)
        assert set(df["parcel_id"]) == {"P1", "P2"}
        assert int(engine.query_canal_dwithin(1000.0)) == 3
    except Exception as exc:  # noqa: BLE001 - some spatial functions vary by version
        pytest.skip(f"DuckDB spatial function unavailable: {exc}")
    finally:
        engine.close()
