"""Step 6 (part B) - Interactive Streamlit + Folium geospatial dashboard.

Run with::

    streamlit run app/dashboard.py

It visualises farm parcels, the polygonised crop-stress zones and OSM canals,
and exposes the parameterised spatial queries (parcel stress overlap, canal
proximity, topology audit) through live controls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Allow `streamlit run app/dashboard.py` without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import folium  # noqa: E402
import geopandas as gpd  # noqa: E402
import streamlit as st  # noqa: E402
from streamlit_folium import st_folium  # noqa: E402

from agrigeo.config import get_settings  # noqa: E402
from agrigeo.spatial_db import get_engine, load_layers  # noqa: E402

st.set_page_config(page_title="AgriGeo-Query", layout="wide")


@st.cache_resource(show_spinner=False)
def _engine(prefer: str | None):
    return get_engine(get_settings(), prefer or None)


@st.cache_data(show_spinner=False)
def _layers():
    return load_layers(get_settings())


def _stress_colour(fraction: float) -> str:
    if fraction >= 0.5:
        return "#b30000"
    if fraction >= 0.3:
        return "#e34a33"
    if fraction >= 0.15:
        return "#fc8d59"
    return "#fee8c8"


def main() -> None:
    st.title("AgriGeo-Query")
    st.caption("Raster-to-vector crop stress & spatial parcel query engine - Ludhiana, Punjab")

    layers = _layers()
    settings = get_settings()

    with st.sidebar:
        st.header("Spatial engine")
        prefer = st.selectbox(
            "Backend", ["auto", "duckdb", "postgis", "sedona", "geopandas"], index=0
        )
        st.caption(f"AoI: bbox={settings.bbox}  |  {settings.time_range}  |  CRS {settings.crs}")
        st.subheader("At-risk query")
        min_stress_pct = st.slider("Min stressed area (%)", 0, 100, 30, step=5)
        max_canal_dist = st.slider("Max canal distance (m)", 0, 8000, 2000, step=250)

    try:
        engine = _engine(None if prefer == "auto" else prefer)
    except Exception as exc:  # noqa: BLE001
        st.error(f"No spatial engine available yet: {exc}")
        st.info("Run `python -m agrigeo.cli all` to build the data first.")
        return

    summary = engine.summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Farm parcels", f"{summary['total_parcels']:,}")
    c2.metric("Farmland (ha)", f"{summary['total_hectares']:,.1f}")
    c3.metric("Stressed farmland", f"{summary['pct_stressed_farmland']:.1f}%")
    c4.metric("Stress zones", f"{summary['stress_zones']:,}")

    if summary.get("canal_stress_by_band"):
        st.subheader("Irrigation canal impact (mean stress fraction by distance band)")
        st.json(summary["canal_stress_by_band"])
    st.caption(f"Spatial engine in use: `{summary.get('engine')}`")

    at_risk = engine.parcels_at_risk(
        min_stress_pct=float(min_stress_pct), max_canal_dist_m=float(max_canal_dist)
    )

    col_map, col_data = st.columns([3, 2])
    with col_map:
        st.subheader("Map")
        wgs = at_risk.to_crs(4326) if len(at_risk) else at_risk
        if len(at_risk):
            # Centroid must be computed in the projected CRS (metres), then
            # transformed to WGS84 for the Folium map centre.
            centroid = at_risk.geometry.union_all().centroid
            point = gpd.GeoSeries([centroid], crs=at_risk.crs).to_crs(4326).iloc[0]
            centre = [float(point.y), float(point.x)]
        else:
            centre = [30.875, 75.85]
        fmap = folium.Map(location=centre, zoom_start=12, tiles="OpenStreetMap", control_scale=True)
        folium.TileLayer(
            tiles="https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2023_3857/default/g/{z}/{y}/{x}.jpg",
            attr="Sentinel-2 cloudless by EOX (CC BY-NC-SA 4.0)",
            name="Sentinel-2 cloudless",
            overlay=True,
            show=False,
        ).add_to(fmap)

        if len(wgs):
            folium.GeoJson(
                json.loads(wgs.to_json()),
                name=f"At-risk parcels ({len(wgs)})",
                style_function=lambda feat: {
                    "fillColor": _stress_colour(feat["properties"].get("stressed_fraction", 0)),
                    "color": "#333333",
                    "weight": 0.4,
                    "fillOpacity": 0.75,
                },
                tooltip=folium.GeoJsonTooltip(
                    fields=["parcel_id", "crop_type", "stressed_fraction", "canal_dist_m"],
                    aliases=["Parcel", "Crop", "Stress fraction", "Canal (m)"],
                    localize=True,
                ),
            ).add_to(fmap)

        zones = layers["stress_zones"]
        if len(zones):
            folium.GeoJson(
                json.loads(zones.to_crs(4326).to_json()),
                name="Stress zones",
                style_function=lambda _feat: {
                    "color": "#7a0000",
                    "weight": 0.8,
                    "fillOpacity": 0.05,
                },
                show=False,
            ).add_to(fmap)

        canals = layers["canals"]
        if len(canals):
            folium.GeoJson(
                json.loads(canals.to_crs(4326).to_json()),
                name="OSM canals",
                style_function=lambda _feat: {"color": "#1f6feb", "weight": 2.0},
            ).add_to(fmap)

        folium.LayerControl(collapsed=False).add_to(fmap)
        st_folium(fmap, height=560, use_container_width=True)

    with col_data:
        st.subheader(f"At-risk parcels ({len(at_risk):,})")
        if len(at_risk):
            display_cols = [
                c
                for c in [
                    "parcel_id",
                    "crop_type",
                    "area_hectares",
                    "stressed_fraction",
                    "canal_dist_m",
                ]
                if c in at_risk.columns
            ]
            st.dataframe(
                at_risk[display_cols].sort_values("stressed_fraction", ascending=False), height=260
            )
            st.download_button(
                "Download GeoJSON",
                data=at_risk.to_json(),
                file_name="parcels_at_risk.geojson",
                mime="application/geo+json",
            )
        else:
            st.info("No parcels match the current thresholds.")

        st.subheader("Spatial SQL explorer")
        st.code(
            "SELECT p.parcel_id,\n"
            "       SUM(ST_Area(ST_Intersection(p.geom, s.geom))) / ST_Area(p.geom) AS stressed_fraction\n"
            "FROM farm_parcels p\n"
            "JOIN stress_zones s ON ST_Intersects(p.geom, s.geom)\n"
            "GROUP BY p.parcel_id, p.geom\n"
            "ORDER BY stressed_fraction DESC;",
            language="sql",
        )
        with st.expander("Run the three core spatial queries"):
            if st.button("Parcel stress overlap"):
                st.dataframe(engine.query_parcel_stress_overlap(min_stress_pct), height=200)
            if st.button("Canal proximity bands"):
                st.dataframe(engine.query_canal_proximity())
            if st.button("Topology audit (DE-9IM)"):
                st.dataframe(engine.query_topology_audit())


if __name__ == "__main__":
    main()
