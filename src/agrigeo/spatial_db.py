"""Step 5 - Hybrid spatial SQL engine.

One query interface, four interchangeable backends:

* **PostGIS** (``postgis/postgis:16-3.4`` via docker-compose) - GiST-indexed.
* **Apache Sedona** (PySpark local mode) - ``ST_Relate`` / DE-9IM work.
* **DuckDB Spatial** - the zero-setup fallback engine.
* **GeoPandas / Shapely** - pure-Python reference used by the tests and as the
  guaranteed-offline last resort.

The same spatial predicates are used everywhere: ``ST_Intersects``,
``ST_DWithin`` / ``ST_Distance``, ``ST_Area``, ``ST_Intersection`` and, for the
topology audit, ``ST_Relate`` / ``ST_Within``.
"""

from __future__ import annotations

import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree

from .config import Settings

HA_TO_M2 = 10_000.0

# --------------------------------------------------------------------------- #
# SQL (PostGIS / DuckDB Spatial / Sedona share the PostGIS-style function names)
# --------------------------------------------------------------------------- #
SQL_PARCEL_STRESS = """
WITH overlap AS (
    SELECT p.parcel_id AS parcel_id,
           SUM(ST_Area(ST_Intersection(p.geom, s.geom))) AS stressed_area_m2
    FROM farm_parcels p
    JOIN stress_zones s ON ST_Intersects(p.geom, s.geom)
    GROUP BY p.parcel_id
)
SELECT p.parcel_id, p.crop_type, p.area_hectares,
       ROUND(o.stressed_area_m2, 3) AS stressed_area_m2,
       ROUND(o.stressed_area_m2 / ST_Area(p.geom), 6) AS stressed_fraction
FROM overlap o
JOIN farm_parcels p ON p.parcel_id = o.parcel_id
ORDER BY stressed_fraction DESC
"""

SQL_CANAL_DIST = """
SELECT p.parcel_id AS parcel_id, MIN(ST_Distance(p.geom, c.geom)) AS canal_dist_m
FROM farm_parcels p CROSS JOIN canals c
GROUP BY p.parcel_id
"""

SQL_CANAL_PROXIMITY = """
WITH nearest AS (
    SELECT p.parcel_id AS parcel_id, MIN(ST_Distance(p.geom, c.geom)) AS canal_dist_m
    FROM farm_parcels p CROSS JOIN canals c
    GROUP BY p.parcel_id
),
stress AS (
    SELECT p.parcel_id AS parcel_id,
           COALESCE(SUM(ST_Area(ST_Intersection(p.geom, s.geom))) / ST_Area(p.geom), 0.0) AS stress_fraction
    FROM farm_parcels p
    LEFT JOIN stress_zones s ON ST_Intersects(p.geom, s.geom)
    GROUP BY p.parcel_id, p.geom
)
SELECT CASE WHEN n.canal_dist_m <= {near} THEN 'near'
            WHEN n.canal_dist_m >= {far}  THEN 'far'
            ELSE 'mid' END AS distance_band,
       COUNT(*) AS parcels,
       ROUND(AVG(s.stress_fraction), 6) AS mean_stress_fraction,
       ROUND(MIN(n.canal_dist_m), 2) AS min_dist_m,
       ROUND(MAX(n.canal_dist_m), 2) AS max_dist_m
FROM nearest n
JOIN stress s ON s.parcel_id = n.parcel_id
GROUP BY 1
ORDER BY 1
"""

SQL_CANAL_DWITHIN = """
SELECT COUNT(DISTINCT p.parcel_id) AS parcels_within_canal
FROM farm_parcels p
JOIN canals c ON ST_DWithin(p.geom, c.geom, {near})
"""

SQL_TOPOLOGY_AUDIT = """
SELECT CASE WHEN ST_Within(s.geom, p.geom) THEN 'zone_within_parcel'
            WHEN ST_Within(p.geom, s.geom) THEN 'parcel_within_zone'
            ELSE 'boundary_crossing' END AS relationship,
       COUNT(*) AS pairs,
       MIN(ST_Relate(p.geom, s.geom)) AS sample_de9im
FROM farm_parcels p
JOIN stress_zones s ON ST_Intersects(p.geom, s.geom)
GROUP BY 1
ORDER BY pairs DESC
"""


# --------------------------------------------------------------------------- #
# Layer loading
# --------------------------------------------------------------------------- #
def _read_geoparquet(path: Path) -> gpd.GeoDataFrame:
    if Path(path).exists():
        return gpd.read_parquet(path)
    return gpd.GeoDataFrame({"geometry": []}, crs="EPSG:32643")


def load_layers(settings: Settings) -> dict[str, gpd.GeoDataFrame]:
    processed = settings.paths.processed_dir
    return {
        "parcels": _read_geoparquet(processed / "farm_parcels.parquet"),
        "stress_zones": _read_geoparquet(processed / "stress_zones.parquet"),
        "canals": _read_geoparquet(processed / "canals.parquet"),
    }


# --------------------------------------------------------------------------- #
# Reference engine (GeoPandas / Shapely) - always available
# --------------------------------------------------------------------------- #
class GeoPandasEngine:
    """Pure-Python reference implementation. No server, no extensions."""

    name = "geopandas"

    def __init__(
        self, parcels: gpd.GeoDataFrame, zones: gpd.GeoDataFrame, canals: gpd.GeoDataFrame
    ):
        self.parcels = parcels.reset_index(drop=True)
        self.zones = zones.reset_index(drop=True)
        self.canals = canals.reset_index(drop=True)
        self._overlap: pd.DataFrame | None = None
        self._canal_dist: pd.Series | None = None
        self._zone_tree: STRtree | None = None

    # -- lazy caches ------------------------------------------------------- #
    @property
    def _zone_index(self) -> STRtree:
        """Shapely STRtree (R-tree) over the stress-zone geometries."""
        if self._zone_tree is None:
            self._zone_tree = STRtree(np.asarray(self.zones.geometry.values))
        return self._zone_tree

    def _zone_hits(self, geom) -> list[int]:
        """Candidate zone indices whose bounding box touches ``geom`` and that
        actually intersect it (R-tree prune + exact predicate)."""
        zone_geoms = self.zones.geometry.values
        return [int(i) for i in self._zone_index.query(geom) if geom.intersects(zone_geoms[i])]

    def _canal_union(self):
        if len(self.canals) == 0:
            return None
        return self.canals.geometry.union_all()

    def _canal_distance(self) -> pd.Series:
        if self._canal_dist is None:
            union = self._canal_union()
            if union is None:
                self._canal_dist = pd.Series(dtype=float)
            else:
                dist = {
                    row.parcel_id: row.geometry.distance(union) for row in self.parcels.itertuples()
                }
                self._canal_dist = pd.Series(dist, name="canal_dist_m")
        return self._canal_dist

    # -- queries ----------------------------------------------------------- #
    def _stress_overlap(self) -> pd.DataFrame:
        if self._overlap is not None:
            return self._overlap
        zone_geoms = self.zones.geometry.values
        records = []
        for row in self.parcels.itertuples():
            geom = row.geometry
            hits = self._zone_hits(geom)
            if not hits:
                continue
            area = sum(geom.intersection(zone_geoms[i]).area for i in hits)
            records.append(
                {
                    "parcel_id": row.parcel_id,
                    "crop_type": row.crop_type,
                    "area_hectares": float(row.area_hectares),
                    "stressed_area_m2": round(float(area), 3),
                    "stressed_fraction": round(float(area) / geom.area, 6) if geom.area else 0.0,
                }
            )
        self._overlap = pd.DataFrame.from_records(records)
        return self._overlap

    def query_parcel_stress_overlap(self, min_stress_pct: float = 0.0) -> pd.DataFrame:
        df = self._stress_overlap()
        if df.empty:
            return df
        return df[df["stressed_fraction"] * 100.0 >= min_stress_pct].reset_index(drop=True)

    def query_canal_proximity(
        self, near_m: int | None = None, far_m: int | None = None
    ) -> pd.DataFrame:
        near_m = near_m if near_m is not None else 1000
        far_m = far_m if far_m is not None else 3000
        overlap = self._stress_overlap()
        dist = self._canal_distance()
        if dist.empty or overlap.empty:
            return pd.DataFrame(
                columns=[
                    "distance_band",
                    "parcels",
                    "mean_stress_fraction",
                    "min_dist_m",
                    "max_dist_m",
                ]
            )
        merged = overlap.merge(
            dist.rename_axis("parcel_id").reset_index(), on="parcel_id", how="inner"
        )
        merged["distance_band"] = pd.cut(
            merged["canal_dist_m"],
            bins=[-1, near_m, far_m, float("inf")],
            labels=["near", "mid", "far"],
        )
        grouped = (
            merged.groupby("distance_band", observed=True)
            .agg(
                parcels=("parcel_id", "count"),
                mean_stress_fraction=("stressed_fraction", "mean"),
                min_dist_m=("canal_dist_m", "min"),
                max_dist_m=("canal_dist_m", "max"),
            )
            .reset_index()
        )
        grouped["mean_stress_fraction"] = grouped["mean_stress_fraction"].round(6)
        grouped["min_dist_m"] = grouped["min_dist_m"].round(2)
        grouped["max_dist_m"] = grouped["max_dist_m"].round(2)
        return grouped

    def query_topology_audit(self) -> pd.DataFrame:
        """DE-9IM classification: contained vs boundary-crossing relationships."""
        records: dict[str, dict] = {}
        zone_geoms = self.zones.geometry.values
        for prow in self.parcels.itertuples():
            for i in self._zone_hits(prow.geometry):
                zone = zone_geoms[i]
                if zone.within(prow.geometry):
                    key = "zone_within_parcel"
                elif prow.geometry.within(zone):
                    key = "parcel_within_zone"
                else:
                    key = "boundary_crossing"
                bucket = records.setdefault(
                    key, {"relationship": key, "pairs": 0, "sample_de9im": None}
                )
                bucket["pairs"] += 1
                if bucket["sample_de9im"] is None:
                    bucket["sample_de9im"] = prow.geometry.relate(zone)
        if not records:
            return pd.DataFrame(columns=["relationship", "pairs", "sample_de9im"])
        return pd.DataFrame(sorted(records.values(), key=lambda r: -r["pairs"]))

    def query_canal_dwithin(self, near_m: float | None = None) -> int:
        """Count parcels within ``near_m`` of a canal (ST_DWithin semantics)."""
        near = near_m if near_m is not None else 1000.0
        dist = self._canal_distance()
        if dist.empty:
            return 0
        return int((dist <= near).sum())

    def parcels_at_risk(
        self, min_stress_pct: float = 30.0, max_canal_dist_m: float | None = None
    ) -> gpd.GeoDataFrame:
        overlap = self.query_parcel_stress_overlap(min_stress_pct)
        if overlap.empty:
            return self.parcels.iloc[0:0].copy()
        result = self.parcels.merge(
            overlap, on=["parcel_id", "crop_type", "area_hectares"], how="inner"
        )
        dist = self._canal_distance()
        if not dist.empty:
            result = result.merge(
                dist.rename_axis("parcel_id").reset_index(), on="parcel_id", how="left"
            )
        else:
            result["canal_dist_m"] = float("nan")
        if max_canal_dist_m is not None:
            result = result[result["canal_dist_m"] <= max_canal_dist_m]
        return result.reset_index(drop=True)

    def summary(self) -> dict:
        overlap = self._stress_overlap()
        total_ha = float(self.parcels["area_hectares"].sum()) if len(self.parcels) else 0.0
        stressed_ha = (
            float(overlap["stressed_area_m2"].sum() / HA_TO_M2) if not overlap.empty else 0.0
        )
        proximity = self.query_canal_proximity()
        canal_cmp = (
            {
                row.distance_band: round(float(row.mean_stress_fraction), 6)
                for row in proximity.itertuples()
            }
            if len(proximity)
            else {}
        )
        zones_ha = float(self.zones.geometry.area.sum()) / HA_TO_M2 if len(self.zones) else 0.0
        return {
            "total_parcels": int(len(self.parcels)),
            "total_hectares": round(total_ha, 4),
            "stressed_hectares": round(stressed_ha, 4),
            "pct_stressed_farmland": round(stressed_ha / total_ha * 100.0, 4) if total_ha else 0.0,
            "stress_zones": int(len(self.zones)),
            "stress_zones_hectares": round(zones_ha, 4),
            "canals": int(len(self.canals)),
            "parcels_within_canal_near_1000m": self.query_canal_dwithin(1000.0),
            "canal_stress_by_band": canal_cmp,
            "engine": self.name,
        }

    def benchmark(self, max_parcels: int = 600, repeats: int = 3) -> dict:
        """Indexed (Shapely STRtree) vs un-indexed (nested-loop) parcel/zones join.

        Each path is timed ``repeats`` times and the *best* (minimum) wall time is
        kept, which removes warm-up / lazy-index-build noise for a fair comparison.
        """
        parcels = self.parcels
        zones = self.zones
        if len(parcels) == 0 or len(zones) == 0:
            return {"engine": self.name, "available": False, "reason": "empty layers"}

        sample = (
            parcels if len(parcels) <= max_parcels else parcels.sample(max_parcels, random_state=0)
        )
        zone_geoms = list(zones.geometry)
        tree = STRtree(np.asarray(zones.geometry.values))

        def _indexed() -> float:
            t0 = time.perf_counter()
            for geom in sample.geometry:
                for i in tree.query(geom):
                    if geom.intersects(zone_geoms[i]):
                        geom.intersection(zone_geoms[i])
            return (time.perf_counter() - t0) * 1000.0

        def _unindexed() -> float:
            t0 = time.perf_counter()
            for geom in sample.geometry:
                for zone in zone_geoms:
                    if geom.intersects(zone):
                        geom.intersection(zone)
            return (time.perf_counter() - t0) * 1000.0

        indexed_ms = min(_indexed() for _ in range(repeats))
        unindexed_ms = min(_unindexed() for _ in range(repeats))

        return {
            "engine": self.name,
            "available": True,
            "repeats": repeats,
            "parcels_used": int(len(sample)),
            "zones": int(len(zones)),
            "indexed_rtree_ms": round(indexed_ms, 3),
            "unindexed_nested_loop_ms": round(unindexed_ms, 3),
            "speedup_factor": round(unindexed_ms / indexed_ms, 2) if indexed_ms else None,
        }

    def close(self) -> None:  # nothing to release
        return None


# --------------------------------------------------------------------------- #
# SQL engines (DuckDB / PostGIS / Sedona share these query methods)
# --------------------------------------------------------------------------- #
class _SQLSpatialEngine:
    name = "sql"

    def __init__(self, settings: Settings):
        self.settings = settings
        self.layers = load_layers(settings)

    # subclasses must implement ------------------------------------------- #
    def _execute(self, sql: str) -> pd.DataFrame:  # pragma: no cover - abstract
        raise NotImplementedError

    def _execute_dist(self) -> pd.DataFrame:
        return self._execute(SQL_CANAL_DIST)

    # shared query methods ------------------------------------------------ #
    def query_parcel_stress_overlap(self, min_stress_pct: float = 0.0) -> pd.DataFrame:
        df = self._execute(SQL_PARCEL_STRESS)
        if df.empty:
            return df
        df["stressed_fraction"] = df["stressed_fraction"].astype(float)
        return df[df["stressed_fraction"] * 100.0 >= min_stress_pct].reset_index(drop=True)

    def query_canal_proximity(
        self, near_m: int | None = None, far_m: int | None = None
    ) -> pd.DataFrame:
        if len(self.layers["canals"]) == 0:
            return pd.DataFrame(
                columns=[
                    "distance_band",
                    "parcels",
                    "mean_stress_fraction",
                    "min_dist_m",
                    "max_dist_m",
                ]
            )
        near_m = near_m if near_m is not None else self.settings.spatial.canal_near_m
        far_m = far_m if far_m is not None else self.settings.spatial.canal_far_m
        return self._execute(SQL_CANAL_PROXIMITY.format(near=float(near_m), far=float(far_m)))

    def query_topology_audit(self) -> pd.DataFrame:
        try:
            return self._execute(SQL_TOPOLOGY_AUDIT)
        except Exception:  # noqa: BLE001 - DuckDB-Spatial has no ST_Relate (DE-9IM)
            reference = GeoPandasEngine(
                self.layers["parcels"], self.layers["stress_zones"], self.layers["canals"]
            )
            return reference.query_topology_audit()

    def query_canal_dwithin(self, near_m: float | None = None) -> int:
        """Count parcels within ``near_m`` of a canal using ST_DWithin."""
        if len(self.layers["canals"]) == 0:
            return 0
        near = near_m if near_m is not None else self.settings.spatial.canal_near_m
        df = self._execute(SQL_CANAL_DWITHIN.format(near=float(near)))
        return int(df.iloc[0, 0]) if len(df) else 0

    def parcels_at_risk(
        self, min_stress_pct: float = 30.0, max_canal_dist_m: float | None = None
    ) -> gpd.GeoDataFrame:
        parcels = self.layers["parcels"]
        overlap = self.query_parcel_stress_overlap(min_stress_pct)
        if overlap.empty or len(parcels) == 0:
            return parcels.iloc[0:0]
        result = parcels.merge(
            overlap[["parcel_id", "stressed_area_m2", "stressed_fraction"]],
            on="parcel_id",
            how="inner",
        )
        if len(self.layers["canals"]):
            dist = self._execute_dist()
            if not dist.empty:
                result = result.merge(dist, on="parcel_id", how="left")
        else:
            result["canal_dist_m"] = float("nan")
        if max_canal_dist_m is not None:
            result = result[result["canal_dist_m"] <= max_canal_dist_m]
        return result.reset_index(drop=True)

    def summary(self) -> dict:
        reference = GeoPandasEngine(
            self.layers["parcels"], self.layers["stress_zones"], self.layers["canals"]
        )
        base = reference.summary()
        base["engine"] = self.name
        return base

    def benchmark(self, max_parcels: int = 600) -> dict:
        """Server-side indexed join timing (weights the whole query)."""
        if len(self.layers["parcels"]) == 0 or len(self.layers["stress_zones"]) == 0:
            return {"engine": self.name, "available": False, "reason": "empty layers"}
        t0 = time.perf_counter()
        self._execute(SQL_PARCEL_STRESS)
        indexed_ms = (time.perf_counter() - t0) * 1000.0
        reference = GeoPandasEngine(
            self.layers["parcels"], self.layers["stress_zones"], self.layers["canals"]
        ).benchmark(max_parcels)
        return {
            "engine": self.name,
            "available": True,
            "indexed_query_ms": round(indexed_ms, 3),
            "reference_unindexed_nested_loop_ms": reference["unindexed_nested_loop_ms"],
            "reference_parcels_used": reference["parcels_used"],
            "speedup_factor": reference["speedup_factor"],
        }

    def close(self) -> None:
        return None


class DuckDBEngine(_SQLSpatialEngine):
    """Zero-setup fallback: DuckDB + spatial extension over GeoParquet."""

    name = "duckdb"

    def __init__(self, settings: Settings):
        import duckdb

        super().__init__(settings)
        self.con = duckdb.connect(str(settings.database.duckdb_path))
        self.con.execute("INSTALL spatial; LOAD spatial;")
        self._register_views()

    def _register_views(self) -> None:
        mapping = {
            "farm_parcels": self.settings.paths.processed_dir / "farm_parcels.parquet",
            "stress_zones": self.settings.paths.processed_dir / "stress_zones.parquet",
            "canals": self.settings.paths.processed_dir / "canals.parquet",
        }
        for view, path in mapping.items():
            if path.exists():
                # GeoParquet stores the geometry column as "geometry"; the shared
                # SQL uses the conventional PostGIS-ish alias "geom".
                self.con.execute(
                    f"CREATE OR REPLACE VIEW {view} AS "
                    f"SELECT * EXCLUDE (geometry), geometry AS geom "
                    f"FROM read_parquet('{path.as_posix()}')"
                )

    def _execute(self, sql: str) -> pd.DataFrame:
        return self.con.execute(sql).df()

    def close(self) -> None:
        try:
            self.con.close()
        except Exception:  # noqa: BLE001 - best effort
            pass


class PostGISEngine(_SQLSpatialEngine):
    """PostGIS backend (``postgis/postgis:16-3.4``); GiST spatial indexes."""

    name = "postgis"

    def __init__(self, settings: Settings):
        import psycopg

        super().__init__(settings)
        self.con = psycopg.connect(settings.database.postgis_dsn, connect_timeout=5)
        self.con.autocommit = True
        self._prepare()

    def _prepare(self) -> None:
        with self.con.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS postgis;")
        self._load_table("farm_parcels", self.settings.paths.processed_dir / "farm_parcels.parquet")
        self._load_table("stress_zones", self.settings.paths.processed_dir / "stress_zones.parquet")
        self._load_table("canals", self.settings.paths.processed_dir / "canals.parquet")

    def _load_table(self, table: str, path: Path) -> None:
        gdf = _read_geoparquet(path)
        gdf = gdf.to_crs(32643) if len(gdf) else gdf
        with self.con.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {table};")
            cur.execute(f"CREATE TABLE {table} (attrs jsonb, geom geometry(Geometry, 32643));")
            if len(gdf):
                attrs = gdf.drop(columns="geometry").to_dict("records")
                wkt = gdf.geometry.wkt.tolist()
                payload = [(_row_json(rec), wkt[i]) for i, rec in enumerate(attrs)]
                cur.executemany(
                    f"INSERT INTO {table} (attrs, geom) VALUES (%s::jsonb, ST_GeomFromText(%s, 32643));",
                    payload,
                )
            cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_gix ON {table} USING GIST (geom);")

    def _execute(self, sql: str) -> pd.DataFrame:
        rewritten = _rewrite_for_attrs(sql)
        with self.con.cursor() as cur:
            cur.execute(rewritten)
            columns = [c.name for c in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=columns)

    def close(self) -> None:
        try:
            self.con.close()
        except Exception:  # noqa: BLE001
            pass


class SedonaEngine(_SQLSpatialEngine):
    """Apache Sedona (PySpark local mode). Optional - requires apache-sedona."""

    name = "sedona"

    def __init__(self, settings: Settings):
        from sedona.spark import SedonaContext  # type: ignore

        super().__init__(settings)
        builder = SedonaContext.builder().master("local[2]").appName("agrigeo")
        self.spark = SedonaContext.create(builder.getOrCreate())
        self._register_views()

    def _register_views(self) -> None:
        from pyspark.sql import functions as F

        mapping = {
            "farm_parcels": self.settings.paths.processed_dir / "farm_parcels.parquet",
            "stress_zones": self.settings.paths.processed_dir / "stress_zones.parquet",
            "canals": self.settings.paths.processed_dir / "canals.parquet",
        }
        for view, path in mapping.items():
            if not path.exists():
                continue
            raw = self.spark.read.parquet(path.as_posix())
            geom_col = "geometry"
            frame = raw.select(
                *[F.col(c) for c in raw.columns if c != geom_col],
                F.expr(f"ST_GeomFromWKB({geom_col})").alias("geom"),
            )
            frame.createOrReplaceTempView(view)

    def _execute(self, sql: str) -> pd.DataFrame:
        return self.spark.sql(sql).toPandas()

    def close(self) -> None:
        try:
            self.spark.stop()
        except Exception:  # noqa: BLE001
            pass


def _row_json(record: dict) -> str:
    import json

    def _default(value):
        return str(value)

    return json.dumps(record, default=_default)


def _rewrite_for_attrs(sql: str) -> str:
    """Map *column* references onto the PostGIS ``attrs`` JSONB column."""
    replacements = {
        "p.parcel_id": "(p.attrs->>'parcel_id')",
        "p.crop_type": "(p.attrs->>'crop_type')",
        "p.area_hectares": "(p.attrs->>'area_hectares')::double precision",
        "p.parcel_id AS parcel_id": "(p.attrs->>'parcel_id') AS parcel_id",
        "s.zone_id": "(s.attrs->>'zone_id')",
    }
    for source, target in replacements.items():
        sql = sql.replace(source, target)
    return sql


# --------------------------------------------------------------------------- #
# Engine factory
# --------------------------------------------------------------------------- #
def get_engine(settings: Settings, prefer: str | None = None):
    """Return the best available spatial engine.

    Order of preference when ``prefer`` is not given: PostGIS -> DuckDB ->
    GeoPandas. ``prefer='sedona'`` forces the Sedona backend.
    """
    if prefer == "geopandas":
        layers = load_layers(settings)
        return GeoPandasEngine(layers["parcels"], layers["stress_zones"], layers["canals"])
    if prefer == "duckdb":
        return DuckDBEngine(settings)
    if prefer == "postgis":
        return PostGISEngine(settings)
    if prefer == "sedona":
        return SedonaEngine(settings)

    for candidate in ("postgis", "duckdb"):
        try:
            return {"postgis": PostGISEngine, "duckdb": DuckDBEngine}[candidate](settings)
        except Exception:  # noqa: BLE001 - fall through to the next backend
            continue
    layers = load_layers(settings)
    return GeoPandasEngine(layers["parcels"], layers["stress_zones"], layers["canals"])


def write_spatial_benchmark(settings: Settings, prefer: str | None = None) -> dict:
    """Benchmark the chosen engine and persist ``reports/spatial_benchmark.json``."""
    import json

    engine = get_engine(settings, prefer)
    try:
        result = engine.benchmark()
        result["queries"] = {
            "parcel_stress_rows": int(len(engine.query_parcel_stress_overlap(0.0))),
            "canal_proximity_rows": int(len(engine.query_canal_proximity())),
            "topology_rows": int(len(engine.query_topology_audit())),
            "parcels_within_canal_near_m": int(engine.query_canal_dwithin()),
        }
        result["summary"] = engine.summary()
    finally:
        engine.close()

    path = settings.paths.reports_dir / "spatial_benchmark.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["report_path"] = str(path)
    return result


__all__ = [
    "GeoPandasEngine",
    "DuckDBEngine",
    "PostGISEngine",
    "SedonaEngine",
    "get_engine",
    "load_layers",
    "write_spatial_benchmark",
]
