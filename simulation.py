"""
What-if mitigation simulation module.

Lets a user pick a real location, then hypothetically apply one or more
mitigation interventions, and see the trained regression model's predicted
change in LST (and, via src/vulnerability_score.py, the Urban Heat
Vulnerability Score). All four requested intervention types are mapped onto
the model's REAL, already-validated feature set - no new invented feature is
added just to make the simulator look more elaborate:

  - Green cover (trees, parks, green roofs)      -> delta_ndvi (+)
  - Water bodies (ponds, retention basins, blue infrastructure) -> delta_ndwi (+)
  - Cool roofs / reflective & permeable surfaces  -> delta_ndbi (-)
    (documented approximation: the model represents built-environment
    thermal impact via NDBI/impervious_fraction; increasing surface albedo
    or permeability reduces heat retention in a way this project models as
    an effective reduction in that same built-up thermal-contribution axis,
    since no separate albedo/permeability feature exists in the trained
    model. This is disclosed in the UI wherever this intervention is offered.)

This directly supports the "mitigation scenario" angle of a UHI research
paper (e.g. "+20% green cover in the CBD could lower LST by X C").
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_scenario(row: pd.Series, delta_ndvi: float = 0.0, delta_ndbi: float = 0.0,
                    delta_ndwi: float = 0.0, ref_stats: dict | None = None) -> pd.Series:
    """Return a modified copy of a feature row with NDVI/NDBI/NDWI shifted
    and all dependent engineered features recomputed consistently.

    `ref_stats` (the same dict produced by
    feature_engineering.compute_reference_stats on the training corpus),
    if given, lets moisture_index be recomputed correctly when NDWI changes
    (it's a z-scored quantity, and a single row has no distribution of its
    own to re-standardize against). If omitted, moisture_index is left
    unchanged (fine when delta_ndwi == 0, which is the common case for the
    original green-cover/built-up-only scenario).
    """
    new_row = row.copy()
    new_ndvi = float(np.clip(row["NDVI"] + delta_ndvi, -0.2, 0.9))
    new_ndbi = float(np.clip(row["NDBI"] + delta_ndbi, -0.4, 0.55))
    new_ndwi = float(np.clip(row.get("NDWI", 0.0) + delta_ndwi, -0.6, 0.65))
    new_row["NDVI"] = new_ndvi
    new_row["NDBI"] = new_ndbi
    if "NDWI" in new_row:
        new_row["NDWI"] = new_ndwi

    if "built_veg_gap" in new_row:
        new_row["built_veg_gap"] = new_ndbi - new_ndvi
    if "green_fraction" in new_row:
        new_row["green_fraction"] = float(np.clip((new_ndvi + 0.2) / 1.1, 0, 1))
    if "impervious_fraction" in new_row:
        new_row["impervious_fraction"] = float(np.clip((new_ndbi + 0.4) / 0.95, 0, 1))

    if delta_ndwi and "moisture_index" in new_row and ref_stats:
        ndwi_mean, ndwi_std = ref_stats["ndwi_mean"], ref_stats["ndwi_std"]
        rain_mean, rain_std = ref_stats["rain_mean"], ref_stats["rain_std"]
        old_ndwi = float(row.get("NDWI", 0.0))
        rainfall = float(row.get("rainfall_mm", rain_mean))
        rain_z = (rainfall - rain_mean) / (rain_std if rain_std else 1.0)
        new_ndwi_z = (new_ndwi - ndwi_mean) / (ndwi_std if ndwi_std else 1.0)
        new_row["moisture_index"] = 0.6 * new_ndwi_z + 0.4 * rain_z

    return new_row


def run_scenario(model, scaler, feature_cols, base_row: pd.Series,
                  delta_ndvi: float = 0.0, delta_ndbi: float = 0.0, delta_ndwi: float = 0.0,
                  ref_stats: dict | None = None):
    """Predict baseline vs scenario LST for a single location, across all
    three intervention axes (green cover / built-up thermal mitigation /
    water bodies).

    Returns dict with baseline_lst, scenario_lst, delta_c, and the resulting
    NDVI/NDBI/NDWI values.
    """
    base_X = base_row[feature_cols].to_frame().T.astype(float)
    scenario_row = apply_scenario(base_row, delta_ndvi, delta_ndbi, delta_ndwi, ref_stats)
    scen_X = scenario_row[feature_cols].to_frame().T.astype(float)

    if scaler is not None:
        base_in = scaler.transform(base_X)
        scen_in = scaler.transform(scen_X)
    else:
        base_in = base_X
        scen_in = scen_X

    baseline_lst = float(model.predict(base_in)[0])
    scenario_lst = float(model.predict(scen_in)[0])
    return {
        "baseline_lst_c": round(baseline_lst, 2),
        "scenario_lst_c": round(scenario_lst, 2),
        "delta_c": round(scenario_lst - baseline_lst, 2),
        "new_ndvi": round(scenario_row["NDVI"], 3),
        "new_ndbi": round(scenario_row["NDBI"], 3),
        "new_ndwi": round(float(scenario_row.get("NDWI", 0.0)), 3),
        "scenario_row": scenario_row,
    }


def run_batch_scenario(model, scaler, feature_cols, df: pd.DataFrame,
                        delta_ndvi: float = 0.0, delta_ndbi: float = 0.0, delta_ndwi: float = 0.0) -> pd.DataFrame:
    """Apply the same scenario across many rows (e.g. a whole ward/season) and
    return a DataFrame with baseline vs scenario LST per row for map-level
    visualization. (Batch mode intentionally skips the moisture_index
    z-score recompute for delta_ndwi - it's used only in the Methodology
    tab's training-corpus exploration, where NDWI changes aren't offered.)"""
    scenario_df = df.copy()
    scenario_df["NDVI"] = np.clip(scenario_df["NDVI"] + delta_ndvi, -0.2, 0.9)
    scenario_df["NDBI"] = np.clip(scenario_df["NDBI"] + delta_ndbi, -0.4, 0.55)
    if "NDWI" in scenario_df:
        scenario_df["NDWI"] = np.clip(scenario_df["NDWI"] + delta_ndwi, -0.6, 0.65)
    if "built_veg_gap" in scenario_df:
        scenario_df["built_veg_gap"] = scenario_df["NDBI"] - scenario_df["NDVI"]
    if "green_fraction" in scenario_df:
        scenario_df["green_fraction"] = np.clip((scenario_df["NDVI"] + 0.2) / 1.1, 0, 1)
    if "impervious_fraction" in scenario_df:
        scenario_df["impervious_fraction"] = np.clip((scenario_df["NDBI"] + 0.4) / 0.95, 0, 1)

    base_X = df[feature_cols].astype(float)
    scen_X = scenario_df[feature_cols].astype(float)
    if scaler is not None:
        base_X = scaler.transform(base_X)
        scen_X = scaler.transform(scen_X)

    out = df.copy()
    out["baseline_lst_c"] = model.predict(base_X)
    out["scenario_lst_c"] = model.predict(scen_X)
    out["delta_c"] = out["scenario_lst_c"] - out["baseline_lst_c"]
    return out
