"""
Exploratory Data Analysis helpers - reusable figure-producing functions used
both by the standalone EDA script and the Streamlit dashboard.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

sns.set_style("whitegrid")
PALETTE = "rocket"


def fig_correlation_heatmap(df: pd.DataFrame, cols: list[str] | None = None):
    cols = cols or ["NDVI", "NDBI", "NDWI", "dist_river_km", "dist_cbd_km", "dist_green_km",
                     "elevation_m", "air_temp_c", "humidity_pct", "rainfall_mm", "wind_speed_ms", "LST_c"]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, square=True,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix")
    plt.tight_layout()
    return fig


def fig_lst_distribution_by_season(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["winter", "post_monsoon", "monsoon", "pre_monsoon"]
    order = [o for o in order if o in df["season"].unique()]
    sns.boxplot(data=df, x="season", y="LST_c", order=order, palette=PALETTE, ax=ax)
    ax.set_title("Land Surface Temperature Distribution by Season")
    ax.set_xlabel("Season")
    ax.set_ylabel("LST (°C)")
    plt.tight_layout()
    return fig


def fig_lst_by_landuse(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    order = df.groupby("land_use_category")["LST_c"].mean().sort_values(ascending=False).index
    sns.boxplot(data=df, x="land_use_category", y="LST_c", order=order, palette=PALETTE, ax=ax)
    ax.set_title("LST by Land-Use Category")
    ax.set_xlabel("Land-use category")
    ax.set_ylabel("LST (°C)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    return fig


def fig_scatter_index_vs_lst(df: pd.DataFrame, index_col: str):
    fig, ax = plt.subplots(figsize=(7, 5))
    sample = df.sample(min(3000, len(df)), random_state=1)
    sns.scatterplot(data=sample, x=index_col, y="LST_c", hue="season", alpha=0.5, s=18, ax=ax, palette="viridis")
    sns.regplot(data=sample, x=index_col, y="LST_c", scatter=False, ax=ax, color="black", line_kws={"lw": 1.5})
    ax.set_title(f"{index_col} vs LST")
    plt.tight_layout()
    return fig


def fig_spatial_scatter(df: pd.DataFrame, season: str, value_col: str = "LST_c"):
    d = df[df["season"] == season]
    fig, ax = plt.subplots(figsize=(7, 7))
    sc = ax.scatter(d["lon"], d["lat"], c=d[value_col], cmap="inferno", s=14, alpha=0.85)
    plt.colorbar(sc, ax=ax, label=value_col)
    ax.set_title(f"Spatial distribution of {value_col} - {season}")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    return fig


def fig_heat_risk_counts(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7, 5))
    order = ["Low", "Moderate", "High", "Severe"]
    order = [o for o in order if o in df["heat_risk"].unique()]
    counts = df["heat_risk"].value_counts().reindex(order)
    colors = ["#2c7fb8", "#ffff99", "#fd8d3c", "#e31a1c"][: len(order)]
    ax.bar(counts.index.astype(str), counts.values, color=colors)
    ax.set_title("Heat-Risk Category Distribution")
    ax.set_ylabel("Count of grid-cell x season observations")
    plt.tight_layout()
    return fig


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["NDVI", "NDBI", "NDWI", "LST_c", "air_temp_c", "humidity_pct", "rainfall_mm", "wind_speed_ms"]
    cols = [c for c in cols if c in df.columns]
    return df[cols].describe().T.round(3)
