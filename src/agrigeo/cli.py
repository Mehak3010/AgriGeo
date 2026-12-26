"""AgriGeo-Query command line interface.

Usage
-----
    python -m agrigeo.cli ingest       # Step 1: STAC -> masked UTM COGs
    python -m agrigeo.cli indices      # Step 2: NDVI / NDWI / MSAVI2 + weak labels
    python -m agrigeo.cli parcels      # Step 4: OSM canals + synthetic parcels
    python -m agrigeo.cli train        # Step 3: RF + CNN, writes model_metrics.json
    python -m agrigeo.cli vectorize    # Step 4: predicted classes -> stress polygons
    python -m agrigeo.cli benchmark    # Step 5: spatial SQL benchmark
    python -m agrigeo.cli serve        # Step 6: FastAPI service
    python -m agrigeo.cli dashboard    # Step 6: Streamlit dashboard
    python -m agrigeo.cli all          # run ingest -> ... -> benchmark end to end
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_settings


def _print(payload: dict) -> None:
    print(json.dumps(payload, indent=2, default=str))


def cmd_ingest(args) -> dict:
    from .stac_ingest import run_ingest

    settings = load_settings(args.config)
    return run_ingest(settings, max_scenes=args.scenes, overwrite=args.overwrite)


def cmd_indices(args) -> dict:
    from .model_train import write_indices_raster

    settings = load_settings(args.config)
    path = write_indices_raster(settings)
    return {"status": "ok", "indices_path": str(path)}


def cmd_parcels(args) -> dict:
    from .parcels_osm import build_vector_layers

    settings = load_settings(args.config)
    return build_vector_layers(settings)


def cmd_train(args) -> dict:
    from .model_train import run_training

    settings = load_settings(args.config)
    return run_training(settings)


def cmd_vectorize(args) -> dict:
    from .vectorize import vectorize_stress

    settings = load_settings(args.config)
    zones = vectorize_stress(settings)
    return {"status": "ok", "zones": int(len(zones))}


def cmd_benchmark(args) -> dict:
    from .spatial_db import write_spatial_benchmark

    settings = load_settings(args.config)
    return write_spatial_benchmark(settings, prefer=args.engine)


def cmd_serve(args) -> None:
    import uvicorn

    uvicorn.run("agrigeo.api:app", host=args.host, port=args.port, reload=args.reload)


def cmd_dashboard(args) -> None:
    import subprocess
    import sys

    dashboard = Path(__file__).resolve().parents[2] / "app" / "dashboard.py"
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", str(dashboard), "--server.port", str(args.port)],
        check=True,
    )


def cmd_all(args) -> dict:
    results: dict[str, object] = {}
    results["ingest"] = cmd_ingest(args)
    if args.config is None:
        from .config import get_settings

        settings = get_settings()
    else:
        settings = load_settings(args.config)
    from .model_train import write_indices_raster
    from .parcels_osm import build_vector_layers
    from .vectorize import vectorize_stress

    results["indices"] = {"indices_path": str(write_indices_raster(settings))}
    results["parcels"] = build_vector_layers(settings)
    results["train"] = cmd_train(args)
    results["vectorize"] = {"zones": int(len(vectorize_stress(settings)))}
    results["benchmark"] = cmd_benchmark(args)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agrigeo", description="AgriGeo-Query CLI")
    parser.add_argument(
        "--config", default=None, help="path to a YAML config (default config/aoi_punjab.yaml)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="STAC search + windowed COG ingestion")
    p_ingest.add_argument(
        "--scenes", type=int, default=1, help="how many least-cloudy scenes to ingest"
    )
    p_ingest.add_argument("--overwrite", action="store_true", help="re-download even if cached")
    p_ingest.set_defaults(func=cmd_ingest)

    sub.add_parser("indices", help="compute NDVI/NDWI/MSAVI2 + weak labels").set_defaults(
        func=cmd_indices
    )
    sub.add_parser("parcels", help="OSM canals + synthetic cadastral parcels").set_defaults(
        func=cmd_parcels
    )
    sub.add_parser("train", help="train RF + CNN and write metrics").set_defaults(func=cmd_train)
    sub.add_parser("vectorize", help="polygonise predicted stress classes").set_defaults(
        func=cmd_vectorize
    )

    p_bench = sub.add_parser("benchmark", help="benchmark the spatial SQL engine")
    p_bench.add_argument(
        "--engine", default=None, choices=[None, "postgis", "sedona", "duckdb", "geopandas"]
    )
    p_bench.set_defaults(func=cmd_benchmark)

    p_serve = sub.add_parser("serve", help="run the FastAPI service")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--reload", action="store_true")
    p_serve.set_defaults(func=cmd_serve)

    p_dash = sub.add_parser("dashboard", help="run the Streamlit dashboard")
    p_dash.add_argument("--port", type=int, default=8501)
    p_dash.set_defaults(func=cmd_dashboard)

    p_all = sub.add_parser("all", help="run the full pipeline end to end")
    p_all.add_argument("--scenes", type=int, default=1)
    p_all.add_argument("--overwrite", action="store_true")
    p_all.add_argument(
        "--engine", default=None, choices=[None, "postgis", "sedona", "duckdb", "geopandas"]
    )
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    result = args.func(args)
    if isinstance(result, dict):
        _print(result)


if __name__ == "__main__":
    main()
