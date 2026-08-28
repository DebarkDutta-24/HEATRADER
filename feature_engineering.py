"""
Feature engineering - now location-agnostic (universal), so the same trained
model can score any real-world location, not just the Kolkata training grid.

Turns a raw spatial dataset (or a single real-location row assembled by
src/location_pipeline.py) into a model-ready feature table:
  - encodes season (standard meteorological, hemisphere-aware) as dummies
  - derives interaction / composite indices used in UHI literature
    (built-vegetation gap, green/impervious fraction, moisture index, heat index)
  - defines the heat-risk classification target from LST quantiles (training only)
  - produces a train/test split helper

Design note: land-use category dummies (lu_cbd, lu_park_green, ...) and the
Kolkata-specific "distance to CBD" feature are still computed on the Kolkata
training corpus (kept for the Kolkata Explorer / methodology tab's EDA), but
are intentionally EXCLUDED from the model's feature set (see
UNIVERSAL_FEATURE_COLUMNS) because they don't generalize to arbitrary
locations. Every feature the trained model actually uses is something that
can be computed for any point on Earth from real API data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEASON_ORDER = ["winter", "spring", "summer", "autumn"]
RISK_LABELS = ["Low", "Moderate", "High", "Severe"]


def compute_reference_stats(df: pd.DataFrame) -> dict:
    """Compute the reference mean/std (from the training corpus) needed to
    z-score moisture_index consistently at single-location inference time,
    where a lone row has no distribution of its own to standardize against."""
    return {
        "ndwi_mean": float(df["NDWI"].mean()), "ndwi_std": float(df["NDWI"].std()),
        "rain_mean": float(df["rainfall_mm"].mean()), "rain_std": float(df["rainfall_mm"].std()),
    }


def add_engineered_features(df: pd.DataFrame, ref_stats: dict | None = None) -> pd.DataFrame:
    """Add composite indices, proximity features, encodings, and heat index.

    Parameters
    ----------
    ref_stats : optional dict with keys ndwi_mean/ndwi_std/rain_mean/rain_std.
        Pass this (computed once via `compute_reference_stats` on the training
        corpus) when engineering features for a *single* real-world location,
        since that row alone has no distribution to z-score against. If
        omitted, stats are computed from `df` itself (fine for the full
        training grid / batch EDA use).
    """
    df = df.copy()

    # --- Composite spectral indices ---
    df["built_veg_gap"] = df["NDBI"] - df["NDVI"]
    df["green_fraction"] = np.clip((df["NDVI"] + 0.2) / 1.1, 0, 1)
    df["impervious_fraction"] = np.clip((df["NDBI"] + 0.4) / 0.95, 0, 1)

    if ref_stats is None:
        ndwi_mean, ndwi_std = df["NDWI"].mean(), df["NDWI"].std()
        rain_mean, rain_std = df["rainfall_mm"].mean(), df["rainfall_mm"].std()
    else:
        ndwi_mean, ndwi_std = ref_stats["ndwi_mean"], ref_stats["ndwi_std"]
        rain_mean, rain_std = ref_stats["rain_mean"], ref_stats["rain_std"]
    ndwi_z = (df["NDWI"] - ndwi_mean) / (ndwi_std if ndwi_std else 1.0)
    rain_z = (df["rainfall_mm"] - rain_mean) / (rain_std if rain_std else 1.0)
    df["moisture_index"] = 0.6 * ndwi_z + 0.4 * rain_z

    # --- Proximity-based features (universal: distance to nearest water body
    # / nearest large green space - computed for real locations via OSM in
    # src/landcover_osm.py, and for the Kolkata training corpus via
    # src/data_generation.py's river/green-landmark distances). ---
    if "dist_river_km" in df.columns:
        df["log_dist_river_km"] = np.log1p(df["dist_river_km"])
    if "dist_green_km" in df.columns:
        df["log_dist_green_km"] = np.log1p(df["dist_green_km"])
    if "dist_river_km" in df.columns and "dist_green_km" in df.columns:
        df["proximity_to_cooling_source"] = 1 / (1 + np.minimum(df["dist_river_km"], df["dist_green_km"]))
    # Kolkata-only (kept for the Kolkata Explorer EDA tab; not used as a model feature).
    if "dist_cbd_km" in df.columns:
        df["log_dist_cbd_km"] = np.log1p(df["dist_cbd_km"])

    # --- Categorical encodings ---
    df["season"] = pd.Categorical(df["season"], categories=SEASON_ORDER, ordered=True)
    if "land_use_category" in df.columns:
        df = pd.get_dummies(df, columns=["land_use_category"], prefix="lu")
    season_dummies = pd.get_dummies(df["season"], prefix="season")
    for col in [f"season_{s}" for s in SEASON_ORDER]:
        if col not in season_dummies.columns:
            season_dummies[col] = False
    df = pd.concat([df, season_dummies], axis=1)

    # --- Heat index (simplified apparent temperature from temp + humidity) ---
    T = df["air_temp_c"]
    RH = df["humidity_pct"]
    df["heat_index_c"] = T + 0.05 * RH * (T > 27).astype(int) - 0.1 * (100 - RH) * (T > 27).astype(int) * 0.02

    return df


def add_heat_risk_labels(df: pd.DataFrame, target_col: str = "LST_c", n_classes: int = 4) -> pd.DataFrame:
    """Derive a categorical heat-risk label from LST quantiles (per-season, so
    each season contributes its own relative hot/cold spots). Used to build
    the TRAINING corpus's classification target; single real-location
    inference uses the trained classifier directly instead (see
    src/location_pipeline.py)."""
    df = df.copy()

    labels = RISK_LABELS[:n_classes]
    df["heat_risk"] = pd.Series(index=df.index, dtype="object")
    for season_val in df["season"].unique():
        mask = df["season"] == season_val
        try:
            binned = pd.qcut(df.loc[mask, target_col], q=n_classes, labels=labels)
        except ValueError:
            binned = pd.cut(df.loc[mask, target_col], bins=n_classes, labels=labels)
        df.loc[mask, "heat_risk"] = binned.astype(str)
    df["heat_risk"] = pd.Categorical(df["heat_risk"], categories=RISK_LABELS[:n_classes], ordered=True)
    return df


# Universal feature set: every one of these can be computed for ANY real-world
# location from live API data (see src/real_weather.py + src/landcover_osm.py),
# which is why land-use dummies (lu_*) and the Kolkata-only dist_cbd_km /
# log_dist_cbd_km are deliberately excluded here.
UNIVERSAL_FEATURE_COLUMNS = [
    "NDVI", "NDBI", "NDWI",
    "dist_river_km", "dist_green_km", "elevation_m",
    "air_temp_c", "humidity_pct", "rainfall_mm", "wind_speed_ms",
    "built_veg_gap", "green_fraction", "impervious_fraction", "moisture_index",
    "log_dist_river_km", "log_dist_green_km",
    "proximity_to_cooling_source", "heat_index_c",
]

# Backward-compatible alias used by earlier code / notebooks.
FEATURE_COLUMNS_BASE = UNIVERSAL_FEATURE_COLUMNS


def get_feature_columns(df: pd.DataFrame, universal_only: bool = True) -> list[str]:
    """Return the model's feature columns.

    universal_only=True (default): base universal features + season dummies
    only - this is what the trained regressor/classifier actually use, so the
    same model works for any location worldwide.

    universal_only=False: also include land-use dummies (lu_*) - useful only
    for exploring the Kolkata training corpus itself, never for real-location
    inference (a global search result has no "lu_cbd" style tag).
    """
    cols = list(UNIVERSAL_FEATURE_COLUMNS)
    cols += [c for c in df.columns if c.startswith("season_")]
    if not universal_only:
        cols += [c for c in df.columns if c.startswith("lu_")]
    return [c for c in cols if c in df.columns]


def build_model_table(raw_df: pd.DataFrame):
    """Full pipeline: raw -> engineered features + regression target + risk class."""
    df = add_engineered_features(raw_df)
    df = add_heat_risk_labels(df)
    feature_cols = get_feature_columns(df)
    return df, feature_cols


def split_data(df: pd.DataFrame, feature_cols: list[str], target_col: str,
                test_size: float = 0.2, random_state: int = 42, stratify_col: str = None):
    X = df[feature_cols]
    y = df[target_col]
    stratify = df[stratify_col] if stratify_col else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)
