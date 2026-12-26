# AgriGeo-Query

**Raster-to-vector crop stress detection and spatial parcel intelligence**

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/Mehak3010/AgriGeo/actions/workflows/ci.yml/badge.svg)](https://github.com/Mehak3010/AgriGeo/actions/workflows/ci.yml)

AgriGeo-Query is an end-to-end geospatial pipeline that turns Sentinel-2 imagery
of Punjab's agricultural belt into queryable, parcel-level crop stress insights.
It covers satellite ingestion, spectral analysis, deep learning, vectorisation,
spatial SQL, a REST API and an interactive map.

## Highlights

- **Cloud-native ingestion:** STAC search with windowed HTTP range reads, SCL cloud masking and Cloud-Optimised GeoTIFF output.
- **Leakage-aware evaluation:** a spatial north/south split separates training and test areas.
- **Two model families:** a 3-block spectral CNN benchmarked against a Random Forest.
- **Multi-backend spatial SQL:** PostGIS, DuckDB Spatial, Apache Sedona and GeoPandas behind one interface.
- **Production tooling:** FastAPI, a multi-stage Docker build, Compose orchestration, Ruff and pytest in CI.

## Dashboard

![Dashboard overview](docs/img/overview.png)

| Parcel stress and canals | Satellite view |
| --- | --- |
| ![Parcel stress map](docs/img/stress-map.png) | ![Stress zones on Sentinel-2](docs/img/satellite.png) |

![Spatial query results](docs/img/spatial-queries.png)

## Results

Ludhiana area of interest, scene `S2B_43REQ_20250205_0_L2A` (5 February 2025).

| Scale | Value |
| --- | --- |
| Raster processed | 1,925 × 1,677 px at 10 m |
| Farm parcels analysed (synthetic) | 2,500 (7,664 ha) |
| Stress-zone polygons | 338 |
| Parcel area intersecting stress zones | 34.7% |

| Model performance | Random Forest | Spectral CNN |
| --- | --- | --- |
| Macro-F1 | **0.965** | 0.878 |
| Mean IoU | **0.933** | 0.788 |
| Macro precision | **0.963** | 0.888 |
| Macro recall | **0.967** | 0.879 |
| CPU inference (ms/km²) | **2.14** | 8.06 |

Scores measure agreement with NDVI/NDWI-derived labels on 6,228 held-out patches.

## Architecture

```mermaid
flowchart LR
    A[Earth Search STAC<br/>Sentinel-2 L2A] --> B[Ingest<br/>cloud mask + UTM COG]
    B --> C[Spectral indices<br/>NDVI / NDWI / MSAVI2]
    C --> D[Models<br/>CNN + Random Forest]
    D --> V[Vectorise<br/>GeoParquet]
    O[OpenStreetMap] --> P[Canals + parcels]
    P --> S[Spatial SQL engine]
    V --> S
    S --> API[FastAPI]
    S --> DASH[Streamlit + Folium]
```

| Stage | Module | Function |
| --- | --- | --- |
| Ingest | `stac_ingest.py` | Windowed scene reads, cloud/shadow masking, reprojection to EPSG:32643 |
| Indices | `spectral_indices.py` | NDVI, NDWI (Gao), MSAVI2 and reproducible weak labels |
| Model | `model_train.py` | 16×16 spectral patches, spatial split, CNN and Random Forest training |
| Vector | `vectorize.py`, `parcels_osm.py` | Valid stress polygons, OSM canals, synthetic cadastral parcels |
| Spatial SQL | `spatial_db.py` | Stress overlap, canal proximity, DE-9IM topology audit |
| Serve | `api.py`, `app/dashboard.py` | REST endpoints and interactive map |

## Quickstart

```bash
git clone https://github.com/Mehak3010/AgriGeo.git
cd AgriGeo
python -m venv .venv
# Windows: .venv\Scripts\activate    |    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python -m agrigeo.cli all          # run the pipeline end to end
python -m agrigeo.cli dashboard    # http://127.0.0.1:8501
python -m agrigeo.cli serve        # http://127.0.0.1:8000/docs
```

With Docker (includes PostGIS):

```bash
# first create a .env file containing: POSTGRES_PASSWORD=<your-password>
docker compose up --build
```

## API

| Endpoint | Description |
| --- | --- |
| `GET /health` | Service, spatial engine and data status |
| `GET /api/summary` | Area statistics, stressed farmland and canal-distance comparison |
| `GET /api/parcels/at-risk?min_stress_pct=30&max_canal_dist_m=2000` | At-risk parcels as GeoJSON |

## Spatial engines

The engine is selected automatically: **PostGIS**, then **DuckDB Spatial**, then
**GeoPandas/Shapely**. **Apache Sedona** can be selected with `prefer="sedona"`
(requires PySpark).

## Project structure

```
AgriGeo/
├── .github/workflows/    # CI
├── app/                  # Streamlit dashboard
├── config/               # Area, dates, CRS and thresholds
├── src/agrigeo/          # Core pipeline
├── tests/                # Unit and integration tests
├── Dockerfile
└── docker-compose.yml
```

## Testing

```bash
pytest -m "not network"
ruff check src app tests
```

## Scope and roadmap

The current version analyses a single date, uses index-derived labels and uses
synthetic parcels rather than land records. Next steps:

- Field-validated training labels
- Multi-temporal and phenology-aware modelling
- Real cadastral data integration

## License

MIT
