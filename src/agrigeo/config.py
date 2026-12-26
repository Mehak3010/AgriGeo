"""Typed configuration loader for AgriGeo-Query.

The single source of truth is ``config/aoi_punjab.yaml``. This module parses it
into Pydantic models, validates the values, and resolves every relative path
against the repository root so the pipeline can be invoked from anywhere.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

# src/agrigeo/config.py -> parents[2] is the repository root
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "aoi_punjab.yaml"


class StacConfig(BaseModel):
    """Earth Search / STAC catalogue settings."""

    url: str
    collection: str
    assets: dict[str, str]


class Thresholds(BaseModel):
    """Spectral-index thresholds driving the weak-supervision labels."""

    eps: float = 1.0e-6
    ndvi_built_min: float = 0.20
    ndvi_healthy_min: float = 0.45
    ndvi_stress_min: float = 0.35
    ndwi_healthy_min: float = 0.0
    ndwi_stress_max: float = -0.05


class VectorizeConfig(BaseModel):
    """Raster-to-vector polygonisation parameters."""

    min_patch_pixels: int = 8
    simplify_tolerance_m: float = 5.0
    all_touched: bool = True


class ParcelConfig(BaseModel):
    """Synthetic cadastral parcel generation parameters."""

    count: int = 2500
    seed: int = 42
    min_area_ha: float = 0.2
    max_area_ha: float = 6.0
    crop_mix: dict[str, float]

    @field_validator("crop_mix")
    @classmethod
    def _crop_mix_sums_to_one(cls, value: dict[str, float]) -> dict[str, float]:
        total = sum(value.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"parcels.crop_mix must sum to 1.0, got {total}")
        return value


class ModelConfig(BaseModel):
    """Training hyper-parameters."""

    patch_size: int = 16
    train_fraction_north: float = 0.5
    rf_estimators: int = 200
    rf_max_depth: int = 12
    cnn_epochs: int = 6
    cnn_batch_size: int = 256
    cnn_lr: float = 1e-3
    seed: int = 42


class SpatialConfig(BaseModel):
    """Distances used by the spatial SQL queries."""

    canal_near_m: int = 1000
    canal_far_m: int = 3000


class Paths(BaseModel):
    """Storage locations, always resolved to absolute paths."""

    raw_dir: Path
    processed_dir: Path
    reports_dir: Path

    @property
    def scene_dir(self) -> Path:
        return self.raw_dir / "sentinel2"

    def ensure(self) -> None:
        for path in (self.raw_dir, self.processed_dir, self.reports_dir, self.scene_dir):
            path.mkdir(parents=True, exist_ok=True)


class DatabaseConfig(BaseModel):
    """Spatial database connection settings."""

    postgis_dsn: str
    duckdb_path: Path


class Settings(BaseModel):
    """Root configuration object."""

    model_config = ConfigDict(populate_by_name=True)

    name: str
    description: str = ""
    bbox: tuple[float, float, float, float]
    time_range: str = Field(alias="datetime")
    max_cloud_cover: float = 10.0
    resolution_m: int = 10
    crs: str = "EPSG:32643"
    scl_mask_codes: list[int]
    stac: StacConfig
    thresholds: Thresholds
    vectorize: VectorizeConfig
    parcels: ParcelConfig
    model: ModelConfig
    spatial: SpatialConfig
    paths: Paths
    database: DatabaseConfig

    @field_validator("bbox")
    @classmethod
    def _validate_bbox(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        min_lon, min_lat, max_lon, max_lat = value
        if not (min_lon < max_lon and min_lat < max_lat):
            raise ValueError("bbox must be [min_lon, min_lat, max_lon, max_lat] with min < max")
        return value

    def resolve_path(self, relative: str | Path) -> Path:
        """Resolve a repo-relative path string to an absolute path."""
        path = Path(relative)
        return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _resolve_paths(raw: dict[str, Any]) -> dict[str, Any]:
    paths = raw.get("paths", {})
    resolved = {key: (REPO_ROOT / value).resolve() for key, value in paths.items()}
    database = raw.get("database", {})
    if "duckdb_path" in database:
        database["duckdb_path"] = (REPO_ROOT / database["duckdb_path"]).resolve()
    database["postgis_dsn"] = os.getenv("AGRIGEO_POSTGIS_DSN", "")
    return {"paths": resolved, "database": database}


def load_settings(path: str | Path | None = None, *, make_dirs: bool = True) -> Settings:
    """Load and validate the YAML configuration.

    Parameters
    ----------
    path:
        Alternate YAML file. Defaults to ``config/aoi_punjab.yaml``.
    make_dirs:
        Create the data/report directories if they do not yet exist.
    """

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        raise FileNotFoundError(f"configuration file not found: {config_path}")

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw.update(_resolve_paths(raw))
    settings = Settings.model_validate(raw)
    if make_dirs:
        settings.paths.ensure()
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor used by the FastAPI app and dashboards."""
    return load_settings()
