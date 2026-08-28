"""
Interactive heat-risk map builder using folium.
"""
from __future__ import annotations

import folium
from folium.plugins import HeatMap, MarkerCluster
import pandas as pd

from . import geography as geo

RISK_COLORS = {"Low": "#2c7fb8", "Moderate": "#ffeda0", "High": "#fd8d3c", "Severe": "#e31a1c"}


def build_heat_risk_map(df: pd.DataFrame, season: str, value_col: str = "LST_c",
                         risk_col: str = "heat_risk", show_landmarks: bool = True) -> folium.Map:
    d = df[df["season"] == season]
    center = [d["lat"].mean(), d["lon"].mean()]
    m = folium.Map(location=center, zoom_start=11.5, tiles="CartoDB positron")

    heat_data = d[["lat", "lon", value_col]].values.tolist()
    HeatMap(heat_data, radius=14, blur=18, max_zoom=13,
            gradient={"0.2": "#2c7fb8", "0.4": "#7fcdbb", "0.6": "#ffeda0", "0.8": "#fd8d3c", "1.0": "#e31a1c"}
            ).add_to(m)

    if risk_col in d.columns:
        severe = d[d[risk_col] == "Severe"].sample(min(150, (d[risk_col] == "Severe").sum()), random_state=1) \
            if (d[risk_col] == "Severe").sum() > 0 else d.iloc[0:0]
        cluster = MarkerCluster(name="Severe heat-risk points").add_to(m)
        for _, r in severe.iterrows():
            folium.CircleMarker(
                location=[r["lat"], r["lon"]], radius=4,
                color=RISK_COLORS["Severe"], fill=True, fill_opacity=0.8,
                popup=f"{value_col}: {r[value_col]:.1f}°C<br>Risk: {r[risk_col]}",
            ).add_to(cluster)

    if show_landmarks:
        fg = folium.FeatureGroup(name="Landmarks")
        for name, lat, lon, cat in geo.LANDMARKS:
            folium.Marker(
                location=[lat, lon],
                tooltip=f"{name} ({cat})",
                icon=folium.Icon(color="blue", icon="info-sign"),
            ).add_to(fg)
        fg.add_to(m)

    folium.LayerControl().add_to(m)
    return m


def build_world_search_map(center_lat: float = 20.0, center_lon: float = 0.0, zoom: int = 2,
                             marker: tuple | None = None, marker_label: str = "") -> folium.Map:
    """Base world map used in the 'Search Location' stage - lets the user
    click anywhere to pick a point, in addition to search-box results."""
    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles="CartoDB positron")
    if marker is not None:
        folium.Marker(
            location=[marker[0], marker[1]],
            tooltip=marker_label or "Selected location",
            icon=folium.Icon(color="red", icon="fire", prefix="fa"),
        ).add_to(m)
        m.location = [marker[0], marker[1]]
    return m


def build_local_grid_map(grid_df: pd.DataFrame, center_lat: float, center_lon: float,
                          value_col: str = "LST_c", risk_col: str = "heat_risk",
                          radius_m: int = 1500) -> folium.Map:
    """Interactive heat-risk map for a single real-world location, built from
    a small live-queried local grid (see location_pipeline.build_local_heat_grid).
    Every point here comes from a real, independent OSM + weather query - not
    interpolated or fabricated. Points whose live OSM query failed (and were
    not backfilled with a generic fallback) are rendered as distinct gray
    "data unavailable" markers rather than being silently dropped or filled
    with fake heat values."""
    m = folium.Map(location=[center_lat, center_lon], zoom_start=14, tiles="CartoDB positron")

    if len(grid_df) > 0:
        valid = grid_df[grid_df[value_col].notna()] if value_col in grid_df.columns else grid_df
        failed = grid_df[grid_df[value_col].isna()] if value_col in grid_df.columns else grid_df.iloc[0:0]

        if len(valid) > 0:
            heat_data = valid[["lat", "lon", value_col]].values.tolist()
            HeatMap(heat_data, radius=28, blur=32, max_zoom=16,
                    gradient={"0.2": "#2c7fb8", "0.4": "#7fcdbb", "0.6": "#ffeda0", "0.8": "#fd8d3c", "1.0": "#e31a1c"}
                    ).add_to(m)
            for _, r in valid.iterrows():
                color = RISK_COLORS.get(str(r.get(risk_col)), "#999999")
                folium.CircleMarker(
                    location=[r["lat"], r["lon"]], radius=6, color=color, fill=True, fill_opacity=0.85,
                    popup=f"{value_col}: {r[value_col]:.1f}\u00b0C<br>Risk: {r.get(risk_col, 'n/a')}"
                          f"<br>NDVI proxy: {r.get('NDVI', float('nan')):.2f} \u00b7 NDBI proxy: {r.get('NDBI', float('nan')):.2f}",
                ).add_to(m)

        for _, r in failed.iterrows():
            folium.CircleMarker(
                location=[r["lat"], r["lon"]], radius=6, color="#777777", fill=True,
                fill_opacity=0.5, dash_array="3",
                popup=f"\u26a0\ufe0f Live data unavailable for this point"
                      f"{': ' + str(r.get('fail_reason', '')) if r.get('fail_reason') else ''}"
                      f"<br>Excluded from the heat layer (not filled with a fake value).",
            ).add_to(m)

    folium.Marker(location=[center_lat, center_lon], tooltip="Query center",
                   icon=folium.Icon(color="blue", icon="crosshairs", prefix="fa")).add_to(m)
    folium.Circle(location=[center_lat, center_lon], radius=radius_m, color="#555555",
                   weight=1, fill=False, dash_array="4").add_to(m)
    return m
