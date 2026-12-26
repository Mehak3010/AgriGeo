"""Step 4 (part A) - Vector boundaries & synthetic cadastral parcels.

Two independent sources feed the vector side of the engine:

* **Real OSM features** (canals, farmland) pulled via ``osmnx`` / Overpass. This
  is entirely free and key-less but requires internet, so it degrades
  gracefully to an empty layer when unavailable.
* **Synthetic AgriStack-style cadastral parcels**: ~2,500 irregular
  Voronoi/parcels, sized inside the configured hectare band, in EPSG:32643.
"""

from __future__ import annotations

import json
import warnings

import geopandas as gpd
import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from .config import Settings

CRS = "EPSG:32643"
HA_TO_M2 = 10_000.0
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
OVERPASS_HEADERS = {"User-Agent": "AgriGeo-Query/0.1 (open-source research prototype)"}
CANAL_TAG_FILTER = '["waterway"~"canal|drain"]'
FARMLAND_TAG_FILTER = '["landuse"="farmland"]'


def aoi_envelope(settings: Settings) -> Polygon:
    """AoI as a metric polygon in the working CRS."""
    from pyproj import Transformer

    transformer = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    minx, miny, maxx, maxy = transformer.transform_bounds(*settings.bbox, densify_pts=21)
    return box(minx, miny, maxx, maxy)


# --------------------------------------------------------------------------- #
# OpenStreetMap enrichment
# --------------------------------------------------------------------------- #
def fetch_osm_features(settings: Settings) -> dict[str, gpd.GeoDataFrame]:
    """Fetch canals and farmland from OSM. Returns ``{'canals':..., 'farmland':...}``.

    ``osmnx`` is used when available; otherwise a dependency-free Overpass API
    fallback (plain HTTPS via ``requests``) is used so real features are still
    retrieved. Both paths are key-less and free.
    """
    try:
        import osmnx as ox  # type: ignore
    except ImportError:
        return _fetch_overpass_features(settings)

    min_lon, min_lat, max_lon, max_lat = settings.bbox
    bbox = (min_lon, min_lat, max_lon, max_lat)

    def _features(tags: dict) -> gpd.GeoDataFrame:
        if hasattr(ox, "features_from_bbox"):
            return ox.features_from_bbox(bbox=bbox, tags=tags)
        return ox.geometries_from_bbox(min_lat, min_lon, max_lat, max_lon, tags)  # legacy API

    try:
        canals = _features({"waterway": ["canal", "drain"]})
        farmland = _features({"landuse": ["farmland"]})
    except Exception as exc:  # network / Overpass failures should not be fatal
        warnings.warn(f"osmnx fetch failed ({exc!r}); trying Overpass fallback.", stacklevel=2)
        return _fetch_overpass_features(settings)

    canals = _to_crs(canals).pipe(_keep_geom_types, ("LineString", "MultiLineString"))
    farmland = _to_crs(farmland).pipe(_keep_geom_types, ("Polygon", "MultiPolygon"))
    return {"canals": canals, "farmland": farmland}


def _overpass_layer(settings: Settings, tag_filter: str) -> gpd.GeoDataFrame:
    """Fetch OSM ways matching ``tag_filter`` (Overpass QL) as WGS84 geometries."""
    import requests
    from shapely.geometry import LineString, Polygon

    min_lon, min_lat, max_lon, max_lat = settings.bbox
    bbox = f"{min_lat},{min_lon},{max_lat},{max_lon}"
    query = f"[out:json][timeout:90];way{tag_filter}({bbox});out geom;"
    response = requests.post(
        OVERPASS_URL, data={"data": query}, headers=OVERPASS_HEADERS, timeout=180
    )
    response.raise_for_status()

    geometries, osm_ids = [], []
    for element in response.json().get("elements", []):
        coords = element.get("geometry")
        if not coords or len(coords) < 2:
            continue
        points = [(pt["lon"], pt["lat"]) for pt in coords]
        closed = len(points) >= 4 and points[0] == points[-1]
        geometries.append(Polygon(points) if closed else LineString(points))
        osm_ids.append(element.get("id"))
    return gpd.GeoDataFrame({"osm_id": osm_ids, "geometry": geometries}, crs="EPSG:4326")


def _fetch_overpass_features(settings: Settings) -> dict[str, gpd.GeoDataFrame]:
    """Pure-``requests`` Overpass fallback for canals + farmland."""
    empty = {
        "canals": gpd.GeoDataFrame(geometry=[], crs=CRS),
        "farmland": gpd.GeoDataFrame(geometry=[], crs=CRS),
    }
    try:
        canals = _overpass_layer(settings, CANAL_TAG_FILTER)
        farmland = _overpass_layer(settings, FARMLAND_TAG_FILTER)
    except Exception as exc:  # network / Overpass failures should not be fatal
        warnings.warn(
            f"Overpass fetch failed ({exc!r}); continuing with empty layers.", stacklevel=2
        )
        return empty

    canals = _to_crs(canals).pipe(_keep_geom_types, ("LineString", "MultiLineString"))
    farmland = _to_crs(farmland).pipe(_keep_geom_types, ("Polygon", "MultiPolygon"))
    return {"canals": canals, "farmland": farmland}


def _to_crs(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs=CRS)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.to_crs(CRS)


def _keep_geom_types(gdf: gpd.GeoDataFrame, keep: tuple[str, ...]) -> gpd.GeoDataFrame:
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs=CRS)
    return gdf[gdf.geom_type.isin(keep)].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Synthetic parcels (Voronoi)
# --------------------------------------------------------------------------- #
def _voronoi_finite_polygons_2d(vor, radius: float | None = None):
    """Reconstruct infinite Voronoi regions in a 2D diagram (SciPy recipe)."""
    import numpy as np
    from scipy.spatial import Voronoi  # noqa: F401  (typing / clarity)

    new_regions: list[list[int]] = []
    new_vertices = vor.vertices.tolist()

    center = vor.points.mean(axis=0)
    if radius is None:
        radius = float(np.ptp(vor.points, axis=0).max()) * 2.0

    all_ridges: dict[int, list[tuple[int, int, int]]] = {}
    for (p1, p2), (v1, v2) in zip(vor.ridge_points, vor.ridge_vertices, strict=True):
        all_ridges.setdefault(p1, []).append((p2, v1, v2))
        all_ridges.setdefault(p2, []).append((p1, v1, v2))

    for p1, region_index in enumerate(vor.point_region):
        vertices = vor.regions[region_index]
        if all(v >= 0 for v in vertices):
            new_regions.append(vertices)
            continue

        ridges = all_ridges[p1]
        new_region = [v for v in vertices if v >= 0]
        for p2, v1, v2 in ridges:
            if v2 < 0:
                v1, v2 = v2, v1
            if v1 >= 0:
                continue
            t = vor.points[p2] - vor.points[p1]
            t /= np.linalg.norm(t)
            n = np.array([-t[1], t[0]])
            midpoint = vor.points[[p1, p2]].mean(axis=0)
            direction = np.sign(np.dot(midpoint - center, n)) * n
            far_point = vor.vertices[v2] + direction * radius
            new_region.append(len(new_vertices))
            new_vertices.append(far_point.tolist())

        vs = np.asarray([new_vertices[v] for v in new_region])
        c = vs.mean(axis=0)
        angles = np.arctan2(vs[:, 1] - c[1], vs[:, 0] - c[0])
        new_region = [v for _, v in sorted(zip(angles, new_region, strict=True))]
        new_regions.append(new_region)

    return new_regions, np.asarray(new_vertices)


def generate_synthetic_parcels(
    settings: Settings, envelope: Polygon | None = None
) -> gpd.GeoDataFrame:
    """Generate ~``parcels.count`` irregular parcels inside the hectare band."""
    from scipy.spatial import Voronoi

    cfg = settings.parcels
    envelope = envelope if envelope is not None else aoi_envelope(settings)
    minx, miny, maxx, maxy = envelope.bounds
    rng = np.random.default_rng(cfg.seed)

    # Spacing so that the *mean* Voronoi cell meets (min+max)/2 hectares.
    mean_area_m2 = (cfg.min_area_ha + cfg.max_area_ha) / 2.0 * HA_TO_M2
    spacing = float(np.sqrt(mean_area_m2))

    xs = np.arange(minx, maxx + spacing, spacing)
    ys = np.arange(miny, maxy + spacing, spacing)
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    jitter = (rng.random(points.shape) - 0.5) * spacing * 0.6
    points = points + jitter

    vor = Voronoi(points)
    regions, vertices = _voronoi_finite_polygons_2d(vor)

    polygons: list[Polygon] = []
    for region in regions:
        if len(region) < 3:
            continue
        polygon = Polygon(vertices[region])
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        clipped = polygon.intersection(envelope)
        if clipped.is_empty:
            continue
        for part in _iter_polygons(clipped):
            polygons.append(part)

    gdf = gpd.GeoDataFrame({"geometry": polygons}, crs=CRS)
    gdf["area_ha"] = gdf.geometry.area / HA_TO_M2
    gdf = gdf[(gdf["area_ha"] >= cfg.min_area_ha) & (gdf["area_ha"] <= cfg.max_area_ha)]
    gdf = gdf.reset_index(drop=True)

    if len(gdf) > cfg.count:
        keep = rng.choice(len(gdf), size=cfg.count, replace=False)
        gdf = gdf.iloc[np.sort(keep)].reset_index(drop=True)

    gdf["parcel_id"] = [f"PB-LDH-{i:05d}" for i in range(1, len(gdf) + 1)]
    crops = list(cfg.crop_mix.keys())
    weights = np.array([cfg.crop_mix[c] for c in crops], dtype=float)
    weights /= weights.sum()
    gdf["crop_type"] = rng.choice(crops, size=len(gdf), p=weights)
    gdf["district"] = "Ludhiana"
    gdf["area_hectares"] = gdf["area_ha"].round(4)
    gdf["centroid_x"] = gdf.geometry.centroid.x
    gdf["centroid_y"] = gdf.geometry.centroid.y
    return gdf.drop(columns=["area_ha"])


def _iter_polygons(geom):
    if geom.geom_type == "Polygon":
        yield geom
    elif geom.geom_type == "MultiPolygon":
        yield from geom.geoms
    elif geom.geom_type == "GeometryCollection":
        for part in geom.geoms:
            yield from _iter_polygons(part)


def farmland_clip(farmland: gpd.GeoDataFrame, envelope: Polygon) -> Polygon:
    """Best-effort farmland mask from OSM; falls back to the AoI envelope."""
    if farmland is None or len(farmland) == 0:
        return envelope
    union = unary_union(list(farmland.geometry))
    clipped = union.intersection(envelope)
    return clipped if not clipped.is_empty else envelope


def build_vector_layers(settings: Settings) -> dict:
    """Create/save farm parcels + canals; returns a small honest summary."""
    envelope = aoi_envelope(settings)
    osm = fetch_osm_features(settings)

    farmland = osm["farmland"]
    domain = farmland_clip(farmland, envelope)
    # OSM farmland coverage is sparse in rural Punjab, so only clip to it when it
    # can actually host the target parcel count; otherwise use the full AoI envelope.
    cfg = settings.parcels
    mean_area_m2 = (cfg.min_area_ha + cfg.max_area_ha) / 2.0 * HA_TO_M2
    if domain.is_empty or domain.area < cfg.count * mean_area_m2:
        domain = envelope
    parcels = generate_synthetic_parcels(settings, domain)

    parcels_path = settings.paths.processed_dir / "farm_parcels.parquet"
    canals_path = settings.paths.processed_dir / "canals.parquet"
    parcels.to_parquet(parcels_path, index=False)

    canals = osm["canals"]
    canals.to_parquet(canals_path, index=False)

    summary = {
        "parcels_path": str(parcels_path),
        "parcels_count": int(len(parcels)),
        "parcels_total_area_ha": round(float(parcels["area_hectares"].sum()), 2),
        "parcels_mean_area_ha": round(float(parcels["area_hectares"].mean()), 4)
        if len(parcels)
        else 0.0,
        "crop_mix_observed": parcels["crop_type"].value_counts().to_dict(),
        "canals_path": str(canals_path),
        "canals_count": int(len(canals)),
        "osm_farmland_features": int(len(farmland)),
        "crs": CRS,
    }
    (settings.paths.reports_dir / "vector_layers.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
