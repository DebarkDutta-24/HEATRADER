"""
Location analysis orchestration: real-world lat/lon -> real data -> the
SAME trained regression/classification models used throughout this project
-> prediction + SHAP explanation + forecast + ready inputs for what-if
simulation.

This module does NOT retrain or redesign the ML pipeline - it reuses
src/models.py, src/explainability.py, src/forecasting.py, and
src/simulation.py exactly as before. It only assembles a real-data feature
row in the same schema the trained models already expect (see
src/feature_engineering.py UNIVERSAL_FEATURE_COLUMNS).

>>> LAND-COVER DATA SOURCE TIERS (never fabricated, ever) <<<
Land-cover-derived features (NDVI/NDBI/NDWI proxy + green/water distance) are
gathered through a TWO-TIER chain, each tier real and location-specific:

  1. OSM/Overpass (src/landcover_osm.py) - PREFERRED, finest spatial detail
     (real building/vegetation/water counts within a radius). OPTIONAL: if
     every Overpass mirror fails (403/406/502/timeout - observed to happen
     in real-world use, not just under heavy load), the app does NOT break.
  2. NASA POWER global climatology + searched-location population
     (src/global_fallback.py) - INDEPENDENT real data source on completely
     different (US government) infrastructure, works for any point on Earth,
     used automatically when tier 1 fails. Coarser (~50km) resolution and
     honestly labeled as such, but still genuinely real and location-specific
     (visibly different for a desert city vs. a humid one, a megacity vs. a
     small town).

There is NO third tier. If BOTH real sources fail, `assemble_location_row`
raises LocationAnalysisError and the UI shows a plain "Data unavailable"
state - nothing is ever silently substituted, generated, or fabricated.
This is a strict, non-configurable policy: earlier versions of this project
had an opt-in generic placeholder as a last resort; it has been REMOVED
entirely per the project's data-integrity requirement.

Each tier's success/failure and exact retrieved values are recorded on the
returned LocationDataBundle (see `landcover_status`, `osm_counts`,
`climatology_debug`) for the "Data source & debug details" panel in the UI.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import geography as geo
from . import feature_engineering as fe
from . import geo_search
from . import real_weather as rw
from . import landcover_osm as lco
from . import global_fallback as gf


class LocationAnalysisError(Exception):
    """Raised when a real-world location cannot be analyzed (data unavailable)."""


@dataclass
class LocationDataBundle:
    """Everything gathered for one location, with clear real-vs-proxy labels
    and explicit per-source status flags for transparency/debugging."""
    lat: float
    lon: float
    label: str
    season: str
    weather_source: str
    landcover_source: str
    row: pd.Series                     # engineered feature row ready for the model
    raw_inputs: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    weather_status: str = "live"
    # "live_osm" | "live_global_fallback" | "sparse_real_zero"
    landcover_status: str = "live_osm"
    osm_counts: dict = field(default_factory=dict)         # populated when tier 1 (OSM) succeeds
    climatology_debug: dict = field(default_factory=dict)  # populated when tier 2 (NASA POWER) succeeds


def _fetch_landcover_tiered(lat: float, lon: float, label: str, radius_m: int, population: int | None):
    """Try OSM (tier 1), then NASA POWER + population (tier 2). Returns
    (ndvi, ndbi, ndwi, dist_green_km, dist_river_km, landcover_source,
    landcover_status, osm_counts, climatology_debug, warnings).

    Raises LocationAnalysisError if BOTH tiers fail - callers must show a
    plain "Data unavailable" state, never fabricate a value (see module
    docstring)."""
    warnings_list = []

    # --- Tier 1: OSM/Overpass (optional/preferred) ---
    try:
        land = lco.fetch_landcover_proxy(lat, lon, radius_m=radius_m)
        osm_counts = {
            "building_count": land.building_count, "green_count": land.green_count,
            "water_count": land.water_count, "mirror_used": land.mirror_used,
            "radius_m": land.radius_m,
        }
        status = "live_osm"
        if land.building_count + land.green_count + land.water_count == 0:
            status = "sparse_real_zero"
            warnings_list.append(
                "OpenStreetMap returned zero tagged building/green/water features within the search "
                "radius for this exact point. This is a real (not fabricated, not a failure) sparse-"
                "coverage result - try a larger radius if this seems wrong for the area."
            )
        return (land.ndvi_proxy, land.ndbi_proxy, land.ndwi_proxy, land.dist_green_km, land.dist_water_km,
                land.source, status, osm_counts, {}, warnings_list)
    except lco.LandcoverDataError as osm_error:
        warnings_list.append(
            f"\u2139\ufe0f OpenStreetMap (Overpass) land-cover data was unavailable for {label}: {osm_error} "
            f"\u2014 automatically falling back to the independent NASA POWER global data source."
        )

    # --- Tier 2: NASA POWER climatology + real population (independent source) ---
    try:
        clim = gf.fetch_climatology_proxy(lat, lon, population=population, radius_m=radius_m)
        climatology_debug = {
            "reference_lst_c_nasa_power": round(clim.reference_lst_c, 2),
            "annual_precip_mm": round(clim.annual_precip_mm, 1),
            "root_zone_soil_wetness": round(clim.root_zone_soil_wetness, 3),
            "population_used": clim.population_used,
        }
        warnings_list.append(
            f"\u26a0\ufe0f Using the NASA POWER global climatology fallback for {label}'s land-cover-derived "
            f"features (OSM was unavailable). This is real, location-specific data, but coarser "
            f"(~50 km regional resolution) than OSM's local building-level detail - see the debug panel."
        )
        return (clim.ndvi_proxy, clim.ndbi_proxy, clim.ndwi_proxy, clim.dist_green_km, clim.dist_water_km,
                clim.source, "live_global_fallback", {}, climatology_debug, warnings_list)
    except gf.GlobalFallbackDataError as fallback_error:
        warnings_list.append(f"NASA POWER global fallback also failed for {label}: {fallback_error}")

    # --- No tier 3. Both real sources failed: raise, never fabricate. ---
    raise LocationAnalysisError(
        f"Real land-cover data unavailable for {label} ({lat:.4f}, {lon:.4f}) from BOTH the OpenStreetMap "
        f"and NASA POWER sources.\n\n" + "\n".join(warnings_list) +
        f"\n\nNo value is shown for this location's land-cover-driven features, per this project's policy "
        f"of never substituting a generic or fabricated value for missing real data. Please retry."
    )


def assemble_location_row(lat: float, lon: float, label: str, ref_stats: dict,
                            radius_m: int = 1500, month: int | None = None,
                            population: int | None = None) -> LocationDataBundle:
    """Gather real weather (Open-Meteo) + real land-cover data (OSM, falling
    back automatically to NASA POWER, see module docstring) for (lat, lon)
    and build a single-row feature vector in the schema the trained models
    expect.

    `population`, if known (e.g. from the geocoding search result), improves
    the NASA POWER fallback tier's built-up-density proxy; it is optional and
    has no effect when OSM succeeds.

    Raises LocationAnalysisError if EITHER real weather OR real land-cover
    data is unavailable - callers must show a plain "Data unavailable" state
    (see the Analyze tab in app.py), never fabricate a value.
    """
    month = month or pd.Timestamp.today().month
    season = geo.month_to_season(month, latitude=lat)

    # --- Real weather (required, no fallback - Open-Meteo has no known
    # equally-reliable free/keyless alternative for current conditions) ---
    try:
        current = rw.fetch_current_conditions(lat, lon)
        air_temp_c = current.temperature_c
        humidity_pct = current.humidity_pct
        wind_speed_ms = current.wind_speed_ms
        elevation_m = current.elevation_m
        weather_source = current.source
        rainfall_mm = max(current.precipitation_mm * 24, 0.0)  # rough daily scale-up from hourly obs
    except rw.WeatherDataError as e:
        raise LocationAnalysisError(
            f"Live weather data unavailable for {label} ({lat:.4f}, {lon:.4f}): {e}"
        ) from e

    (ndvi, ndbi, ndwi, dist_green_km, dist_river_km, landcover_source, landcover_status,
     osm_counts, climatology_debug, warnings_list) = _fetch_landcover_tiered(
        lat, lon, label, radius_m, population)

    raw_inputs = {
        "air_temp_c": air_temp_c, "humidity_pct": humidity_pct, "wind_speed_ms": wind_speed_ms,
        "elevation_m": elevation_m, "rainfall_mm": rainfall_mm,
        "NDVI": ndvi, "NDBI": ndbi, "NDWI": ndwi,
        "dist_green_km": dist_green_km, "dist_river_km": dist_river_km,
    }

    row_df = pd.DataFrame([{
        "season": season,
        "NDVI": ndvi, "NDBI": ndbi, "NDWI": ndwi,
        "dist_river_km": dist_river_km, "dist_green_km": dist_green_km,
        "elevation_m": elevation_m,
        "air_temp_c": air_temp_c, "humidity_pct": humidity_pct,
        "rainfall_mm": rainfall_mm, "wind_speed_ms": wind_speed_ms,
    }])
    engineered = fe.add_engineered_features(row_df, ref_stats=ref_stats)
    for col in [f"season_{s}" for s in fe.SEASON_ORDER]:
        if col not in engineered.columns:
            engineered[col] = False
    row = engineered.iloc[0]

    return LocationDataBundle(
        lat=lat, lon=lon, label=label, season=season,
        weather_source=weather_source, landcover_source=landcover_source,
        row=row, raw_inputs=raw_inputs, warnings=warnings_list,
        weather_status="live", landcover_status=landcover_status,
        osm_counts=osm_counts, climatology_debug=climatology_debug,
    )


def predict_lst(reg_bundle: dict, bundle: LocationDataBundle) -> float:
    model, scaler, feature_cols = reg_bundle["model"], reg_bundle["scaler"], reg_bundle["features"]
    X = bundle.row[feature_cols].to_frame().T.astype(float)
    X_in = scaler.transform(X) if scaler is not None else X
    return float(model.predict(X_in)[0])


def predict_heat_risk(clf_bundle: dict, bundle: LocationDataBundle):
    model, scaler, feature_cols = clf_bundle["model"], clf_bundle["scaler"], clf_bundle["features"]
    categories = clf_bundle["categories"]
    X = bundle.row[feature_cols].to_frame().T.astype(float)
    X_in = scaler.transform(X) if scaler is not None else X
    pred_idx = int(model.predict(X_in)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_in)[0]
    return categories[pred_idx], (dict(zip(categories, proba)) if proba is not None else None)


def fetch_real_forecast_series(lat: float, lon: float, years_back: int = 5) -> pd.DataFrame:
    """Real historical monthly series for this location (for the Forecast
    stage), built from live ERA5 reanalysis data - NOT the synthetic Kolkata
    weather time series used for the methodology/demo tab.

    Note: this is real historical AIR TEMPERATURE (2m), not LST - true
    historical LST time series would require a satellite archive. It is
    intentionally not relabeled to "LST" anywhere in this pipeline.
    """
    daily = rw.fetch_historical_daily(lat, lon, years_back=years_back)
    monthly = rw.monthly_aggregate(daily)
    return monthly


def build_local_heat_grid(reg_bundle: dict, clf_bundle: dict, center_lat: float, center_lon: float,
                            ref_stats: dict, radius_km: float = 1.2, n: int = 3,
                            month: int | None = None, progress_cb=None,
                            population: int | None = None) -> pd.DataFrame:
    """Build a small local grid of real, independently-queried points around
    a center location for the interactive heat-risk map (also used for
    hotspot detection - see app.py). Each grid point gets its OWN live OSM
    land-cover query when possible (so the map reflects genuine spatial
    variation), automatically falling back to the NASA POWER + population
    proxy per-point if OSM fails there, and reuses the CENTER point's live
    weather reading (reasonable over a ~1-2 km neighborhood, and keeps
    weather API calls to one regardless of grid size).

    A grid point is excluded (marked `live_landcover=False`, NaN LST) if
    BOTH real sources fail for it - never silently filled with a value that
    would look like real spatial variation when it isn't.

    `progress_cb`, if given, is called with (done, total) after each point -
    useful for a Streamlit progress bar since an n x n grid means up to n^2
    live Overpass calls (each with its own NASA POWER fallback if needed).
    """
    month = month or pd.Timestamp.today().month
    try:
        current = rw.fetch_current_conditions(center_lat, center_lon)
    except rw.WeatherDataError as e:
        raise LocationAnalysisError(f"Live weather data unavailable for this location: {e}") from e

    deg_per_km_lat = 1 / 111.0
    deg_per_km_lon = 1 / (111.0 * max(np.cos(np.radians(center_lat)), 0.1))
    offsets = np.linspace(-radius_km, radius_km, n)

    rows = []
    total = n * n
    done = 0
    for dlat_km in offsets:
        for dlon_km in offsets:
            lat = center_lat + dlat_km * deg_per_km_lat
            lon = center_lon + dlon_km * deg_per_km_lon
            point_radius_m = int(radius_km * 1000 / n) + 300
            try:
                (ndvi, ndbi, ndwi, dist_green_km, dist_river_km, _src, status, _osm, _clim, _warn
                 ) = _fetch_landcover_tiered(lat, lon, "", point_radius_m, population)
                data_ok = status in ("live_osm", "live_global_fallback", "sparse_real_zero")
                landcover_tier = status
            except LocationAnalysisError as e:
                done += 1
                if progress_cb:
                    progress_cb(done, total)
                rows.append({"lat": lat, "lon": lon, "LST_c": np.nan, "heat_risk": None,
                             "NDVI": np.nan, "NDBI": np.nan, "live_landcover": False,
                             "landcover_tier": "unavailable", "fail_reason": str(e)})
                continue

            season = geo.month_to_season(month, latitude=lat)
            row_df = pd.DataFrame([{
                "season": season, "NDVI": ndvi, "NDBI": ndbi, "NDWI": ndwi,
                "dist_river_km": dist_river_km, "dist_green_km": dist_green_km,
                "elevation_m": current.elevation_m, "air_temp_c": current.temperature_c,
                "humidity_pct": current.humidity_pct,
                "rainfall_mm": max(current.precipitation_mm * 24, 0.0),
                "wind_speed_ms": current.wind_speed_ms,
            }])
            engineered = fe.add_engineered_features(row_df, ref_stats=ref_stats)
            for col in [f"season_{s}" for s in fe.SEASON_ORDER]:
                if col not in engineered.columns:
                    engineered[col] = False
            row = engineered.iloc[0]

            lst_pred = predict_lst(reg_bundle, LocationDataBundle(
                lat=lat, lon=lon, label="", season=season, weather_source="", landcover_source="", row=row))
            risk, _ = predict_heat_risk(clf_bundle, LocationDataBundle(
                lat=lat, lon=lon, label="", season=season, weather_source="", landcover_source="", row=row))

            rows.append({"lat": lat, "lon": lon, "LST_c": lst_pred, "heat_risk": risk,
                         "NDVI": ndvi, "NDBI": ndbi, "live_landcover": data_ok,
                         "landcover_tier": landcover_tier, "fail_reason": ""})
            done += 1
            if progress_cb:
                progress_cb(done, total)

    return pd.DataFrame(rows)
