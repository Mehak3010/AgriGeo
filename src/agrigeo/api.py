"""Step 6 (part A) - FastAPI spatial query service.

Endpoints
---------
``GET /health``          service + spatial engine status
``GET /api/summary``     AoI statistics (hectares, % stressed, canal comparison)
``GET /api/parcels/at-risk``  parameterised spatial query returning GeoJSON
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response

from . import __version__
from .config import get_settings
from .spatial_db import get_engine, load_layers

logger = logging.getLogger("agrigeo.api")


class _EngineState:
    engine = None
    name: str | None = None
    error: str | None = None


_state = _EngineState()


def _engine():
    """Lazily build (and cache) the best available spatial engine."""
    if _state.engine is None:
        settings = get_settings()
        try:
            _state.engine = get_engine(settings)
            _state.name = _state.engine.name
            _state.error = None
        except Exception as exc:  # noqa: BLE001 - surface the reason via /health
            _state.error = f"{type(exc).__name__}: {exc}"
            raise HTTPException(status_code=503, detail=_state.error) from exc
    return _state.engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        _engine()
    except HTTPException as exc:  # keep serving; /health will report the reason
        logger.warning("spatial engine unavailable at startup: %s", exc.detail)
    yield
    if _state.engine is not None:
        _state.engine.close()


app = FastAPI(title="AgriGeo-Query", version=__version__, lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Service liveness plus spatial engine + data availability."""
    settings = get_settings()
    layers = load_layers(settings)
    try:
        engine_name = _engine().name
        engine_error = None
    except HTTPException as exc:
        engine_name = None
        engine_error = exc.detail
    return {
        "status": "ok" if engine_error is None else "degraded",
        "version": __version__,
        "spatial_engine": engine_name,
        "engine_error": engine_error,
        "crs": settings.crs,
        "data": {
            "farm_parcels": int(len(layers["parcels"])),
            "stress_zones": int(len(layers["stress_zones"])),
            "canals": int(len(layers["canals"])),
        },
    }


@app.get("/api/summary")
def summary() -> dict:
    """AoI statistics: hectares analysed, % stressed farmland, canal effect."""
    return _engine().summary()


@app.get("/api/parcels/at-risk")
def parcels_at_risk(
    min_stress_pct: float = Query(
        30.0, ge=0.0, le=100.0, description="Minimum stressed area share"
    ),
    max_canal_dist_m: float | None = Query(
        2000.0, ge=0.0, description="Max distance to a canal in metres"
    ),
) -> Response:
    """Live parameterised spatial query returning a GeoJSON FeatureCollection."""
    gdf = _engine().parcels_at_risk(
        min_stress_pct=min_stress_pct, max_canal_dist_m=max_canal_dist_m
    )
    return Response(content=gdf.to_json(), media_type="application/geo+json")
