# AgriGeo-Query

**Open-Source Raster-to-Vector Crop Stress & Spatial Parcel Query Engine**

Ingest free Sentinel-2 imagery over an agricultural belt in Punjab, compute
vegetation/water indices, classify crop stress with a lightweight PyTorch CNN
(plus a Random-Forest baseline), vectorise stressed zones into GeoParquet, and
answer sub-second spatial SQL questions over farm parcels and irrigation canals.

> **Cost constraint:** $0. No paid API keys, no credit cards. Runs locally or on
> free tiers. Every data source and dependency is free / open source.

---

## Architecture

```mermaid
flowchart LR
    A[Earth Search STAC<br/>sentinel-2-l2a] -->|windowed HTTP range reads| B[stac_ingest.py<br/>SCL cloud mask + UTM reproject -> COG]
    OSM[OpenStreetMap<br/>Overpass / osmnx] --> P[parcels_osm.py<br/>canals + 2,500 Voronoi parcels]
    B --> C[spectral_indices.py<br/>NDVI / NDWI / MSAVI2 + weak labels]
    C --> D[model_train.py<br/>Patch-CNN + Random Forest]
    D --> V[vectorize.py<br/>rasterio.features.shapes -> GeoParquet]
    P --> S[spatial_db.py<br/>PostGIS / Sedona / DuckDB / GeoPandas]
    V --> S
    S --> API[api.py<br/>FastAPI]
    S --> DASH[dashboard.py<br/>Streamlit + Folium]
```

| Stage | Module | What it does |
| --- | --- | --- |
| 1. Ingest | `stac_ingest.py` | STAC search, windowed read (never the full scene), SCL cloud/shadow mask, reproject to EPSG:32643 @10 m, write COGs |
| 2. Indices | `spectral_indices.py` | NDVI, NDWI (Gao), MSAVI2 with nodata handling; reproducible weak-supervision labels (0/1/2) |
| 3. Model | `model_train.py` | 16×16 spectral patches, **spatial** north/south split (no autocorrelation leakage), RF baseline + 3-block CNN, metrics to JSON |
| 4. Vector | `vectorize.py`, `parcels_osm.py` | Polygonise stress clusters, `make_valid`, area filter, GeoParquet; OSM canals + synthetic cadastral parcels |
| 5. Spatial SQL | `spatial_db.py` | Parcel-stress intersection, canal proximity (`ST_DWithin`), DE-9IM topology audit (`ST_Relate`), indexed vs un-indexed benchmark |
| 6. Serve | `api.py`, `app/dashboard.py` | FastAPI endpoints + interactive Folium map / SQL explorer |

---

## Repository layout

```
agrigeo-query/
├── .github/workflows/ci.yml      # ruff + pytest on every push
├── config/aoi_punjab.yaml        # AoI bbox, dates, CRS, thresholds
├── data/{raw,processed}/         # gitignored caches & artefacts
├── src/agrigeo/                  # the engine (see table above)
├── app/dashboard.py              # Streamlit + Folium dashboard
├── tests/                        # pytest unit + integration tests
├── Dockerfile                    # multi-stage image
├── docker-compose.yml            # PostGIS + FastAPI + Streamlit
├── pyproject.toml / requirements.txt
└── README.md
```

---

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     |    *nix: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # expose the `agrigeo` CLI

# 1 + 2: ingest a scene (free STAC, no keys) and derive indices
python -m agrigeo.cli ingest --scenes 1
python -m agrigeo.cli indices

# 4a: OSM canals + synthetic farm parcels (osmnx optional; Overpass fallback needs no extra deps)
python -m agrigeo.cli parcels

# 3: train the models (CPU) -> reports/model_metrics.json
python -m agrigeo.cli train

# 4b: vectorise predicted stress -> data/processed/stress_zones.parquet
python -m agrigeo.cli vectorize

# 5: benchmark the spatial engine -> reports/spatial_benchmark.json
python -m agrigeo.cli benchmark --engine geopandas   # R-tree vs nested-loop reference
# (PostGIS / DuckDB / Sedona also accept --engine; they need the Docker service / PySpark)

# 6: serve
python -m agrigeo.cli serve        # FastAPI  -> http://127.0.0.1:8000/docs
python -m agrigeo.cli dashboard    # Streamlit -> http://127.0.0.1:8501
```

Or run everything in one shot: `python -m agrigeo.cli all`.

With Docker (PostGIS-backed spatial SQL):

```bash
docker compose up --build
```

---

## Free data sources

| Source | Endpoint | Auth |
| --- | --- | --- |
| Sentinel-2 L2A | `https://earth-search.aws.element84.com/v1` (Earth Search) | none |
| Sentinel-2 L2A (alt.) | Microsoft Planetary Computer STAC | none |
| Canals / farmland / boundaries | OpenStreetMap via Overpass / osmnx | none |

---

## API

| Endpoint | Description |
| --- | --- |
| `GET /health` | service + spatial-engine status, data availability |
| `GET /api/summary` | AoI hectares, % stressed farmland, canal-vs-distance stress |
| `GET /api/parcels/at-risk?min_stress_pct=30&max_canal_dist_m=2000` | parameterised spatial query → GeoJSON |

---

## Spatial engines

`get_engine()` auto-selects, in order: **PostGIS** → **DuckDB Spatial** →
**GeoPandas/Shapely** (guaranteed-offline reference). **Apache Sedona** is
available via `prefer="sedona"`. The same predicates are used everywhere:
`ST_Intersects`, `ST_DWithin`/`ST_Distance`, `ST_Area`, `ST_Intersection`,
`ST_Relate`, `ST_Within`.

---

## Benchmark & model metrics

> **Honest reporting:** the numbers below are only ever filled in by actually
> running the pipeline. Until then they stay as `_pending_`. Runtime artefacts
> live in `reports/` (`model_metrics.json`, `spatial_benchmark.json`,
> `ingest_report.json`, `vectorize_report.json`, `vector_layers.json`) and are
> produced locally, not fabricated here.

| Metric | Random Forest | Spectral CNN |
| --- | --- | --- |
| Macro-F1 | 0.965 | 0.878 |
| Mean IoU | 0.933 | 0.788 |
| Macro precision | 0.963 | 0.888 |
| Macro recall | 0.967 | 0.879 |
| Inference (ms/km², CPU) | 2.14 | 8.06 |
| Train time (s, CPU) | 25.3 | 13.7 |

| Spatial benchmark | Value |
| --- | --- |
| Engine | GeoPandas / Shapely STRtree (reference) |
| Indexed join (ms) | 144.3 |
| Un-indexed nested loop (ms) | 191.1 |
| Speed-up factor | 1.32× |
| Parcels within 1,000 m of a canal | 429 |

**Measured run (Ludhiana AoI, 2025-02-05).** Scene `S2B_43REQ_20250205_0_L2A`
(L2A, 0.005 % cloud) resampled to 1,925 × 1,677 px @10 m EPSG:32643; 2,500
synthetic parcels (7,664.4 ha); 338 stress-zone polygons; 3 OSM canals
(`waterway=canal|drain`). Test split = south half (6,228 patches). 34.7 % of
parcel area intersects a predicted stress zone; mean parcel stress is 0.500
within 1 km of a canal, 0.504 at 1–3 km, 0.458 beyond 3 km. The same
predicates run unchanged on DuckDB-Spatial, PostGIS (GiST) and Sedona via
`--engine`.

---

## Honest limitations

- **Weak supervision, not field truth.** Training labels come from NDVI/NDWI
  thresholds, not ground-truthed crop-stress surveys; metrics measure agreement
  with those thresholds, not agronomic accuracy.
- **Single date window.** Results reflect one Rabi-season window and one scene
  unless more are ingested; no temporal smoothing or phenology model.
- **Synthetic parcels.** The ~2,500 cadastral parcels are a Voronoi/jittered
  grid clipped to OSM farmland when its coverage can host the target count,
  otherwise to the full AoI envelope — **not** real land records
  (AgriStack-style, for demonstration).
- **Cloud gaps.** SCL masking removes clouds/shadows; heavily masked AoIs yield
  fewer training patches, which the pipeline reports rather than hides.
- **Sedona/PostGIS need infra.** Sedona requires PySpark; PostGIS requires the
  Docker service. Both degrade to DuckDB Spatial / GeoPandas automatically.
- **Benchmarks are relative.** Indexed vs nested-loop timings depend on machine,
  data volume and engine version.

## Tests

```bash
pytest -m "not network"   # offline unit + reference-engine integration tests
pytest                    # includes DuckDB-Spatial network tests
ruff check src app tests
```

## License

MIT.
