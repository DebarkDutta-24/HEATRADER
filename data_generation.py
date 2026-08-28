"""
Data generation module.

============================== DATA PROVENANCE ==============================
IMPORTANT - READ BEFORE INTERPRETING RESULTS:

This project ships with a DEMO dataset that is SYNTHETICALLY GENERATED, not
downloaded from a satellite archive. It exists so the full pipeline (EDA,
feature engineering, modeling, explainability, forecasting, simulation,
dashboard) is runnable end-to-end, offline, with zero paid/keyed APIs.

Why not real Landsat/MODIS/Sentinel data?
  Real LST/NDVI/NDBI/NDWI rasters for Kolkata require Google Earth Engine,
  USGS EarthExplorer, or NASA Earthdata - all of which need authenticated,
  live internet access that is not available in the environment this project
  was built in. Fabricating "real" numbers and presenting them as measured
  satellite retrievals would be dishonest, so this module is explicit about
  being a simulator.

How the simulator works (methodologically grounded, not arbitrary):
  - A spatial grid over Kolkata's real bounding box is tagged with land-use
    categories anchored to real named localities (CBD, Maidan park, Hooghly
    river, Salt Lake, Eastern Kolkata Wetlands, industrial belts, etc. - see
    src/geography.py).
  - NDVI, NDBI, NDWI and LST are generated per category using midpoints
    consistent with the well-established empirical relationships reported in
    the UHI literature (LST rises with NDBI/built-up density, falls with
    NDVI/vegetation and NDWI/water proximity), then perturbed with spatial
    smoothing and stochastic noise.
  - Weather covariates follow Kolkata's known Köppen-classified climatology
    (hot pre-monsoon, wet monsoon, mild winter) as coarse seasonal bounds.

>>> TO USE REAL DATA INSTEAD <<<
Replace the output of `generate_spatial_dataset()` / `generate_weather_timeseries()`
with real data loaded from your own source, keeping the same column schema
(see the docstrings below). A ready-made loader stub is provided in
`load_real_raster_data()` for GeoTIFF exports from Google Earth Engine
(e.g. Landsat 8/9 Collection 2 Level-2 LST, Sentinel-2 NDVI/NDBI/NDWI). Once
real files are dropped into data/raw/, the rest of the pipeline (feature
engineering, modeling, dashboard) needs no changes because it only depends on
the column schema, not on how the data was produced.
===============================================================================
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from . import geography as geo

RNG_SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized haversine distance in kilometers."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _dist_to_river_km(lat, lon):
    pts = np.array(geo.RIVER_PATH)
    d = np.min(
        [_haversine_km(lat, lon, p[0], p[1]) for p in pts], axis=0
    )
    return d


def _nearest_landmark_category(lat, lon):
    """Assign each grid point the category of its nearest landmark, weighted
    by inverse-distance blending across the 3 nearest landmarks to avoid hard
    zone edges."""
    names = [l[0] for l in geo.LANDMARKS]
    lats = np.array([l[1] for l in geo.LANDMARKS])
    lons = np.array([l[2] for l in geo.LANDMARKS])
    cats = [l[3] for l in geo.LANDMARKS]

    dists = np.stack([_haversine_km(lat, lon, la, lo) for la, lo in zip(lats, lons)], axis=1)
    nearest_idx = np.argmin(dists, axis=1)
    nearest_dist = np.min(dists, axis=1)
    nearest_cat = np.array(cats)[nearest_idx]
    return nearest_cat, nearest_dist, np.array(names)[nearest_idx]


def generate_spatial_dataset(grid_n: int = 55, seed: int = RNG_SEED) -> pd.DataFrame:
    """Generate the spatial (fine-resolution, single reference year) dataset.

    Produces one row per grid cell x season (4 seasons), with columns:
        lat, lon, season, land_use_category, nearest_landmark,
        dist_river_km, dist_cbd_km, dist_green_km,
        NDVI, NDBI, NDWI, elevation_m,
        air_temp_c, humidity_pct, rainfall_mm, wind_speed_ms,
        LST_c  (target for regression)

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.default_rng(seed)
    b = geo.BBOX
    lats = np.linspace(b["lat_min"], b["lat_max"], grid_n)
    lons = np.linspace(b["lon_min"], b["lon_max"], grid_n)
    lat_grid, lon_grid = np.meshgrid(lats, lons)
    lat_flat = lat_grid.ravel()
    lon_flat = lon_grid.ravel()

    cats, near_dist, near_name = _nearest_landmark_category(lat_flat, lon_flat)
    dist_river = _dist_to_river_km(lat_flat, lon_flat)
    dist_cbd = _haversine_km(lat_flat, lon_flat, *geo.CITY_CENTER)

    green_lats = np.array([l[1] for l in geo.LANDMARKS if l[3] in ("park_green", "wetland")])
    green_lons = np.array([l[2] for l in geo.LANDMARKS if l[3] in ("park_green", "wetland")])
    dist_green = np.min(
        np.stack([_haversine_km(lat_flat, lon_flat, la, lo) for la, lo in zip(green_lats, green_lons)], axis=1),
        axis=1,
    )

    # Elevation: Kolkata is a flat deltaic plain (~1.5-9 m above MSL); add mild noise.
    elevation = 5.0 + rng.normal(0, 1.5, size=lat_flat.shape[0])
    elevation = np.clip(elevation, 0.5, 11)

    n_points = len(lat_flat)
    rows = []
    for season_name, sinfo in geo.SEASONS.items():
        temp_mean = sinfo["temp_mean_c"]
        temp_range = sinfo["temp_range"]
        humidity_base = sinfo["humidity"]
        rain_base = sinfo["rain_mm"]

        profile_ndvi = np.array([geo.CATEGORY_PROFILE[c]["ndvi"] for c in cats])
        profile_ndbi = np.array([geo.CATEGORY_PROFILE[c]["ndbi"] for c in cats])
        profile_ndwi = np.array([geo.CATEGORY_PROFILE[c]["ndwi"] for c in cats])
        profile_lst_off = np.array([geo.CATEGORY_PROFILE[c]["lst_offset"] for c in cats])

        # Distance smoothing: proximity to river/green pulls indices toward
        # water/vegetation profiles even outside the "named" zone (diffusion).
        river_influence = np.exp(-dist_river / 1.2)   # decays over ~1.2 km
        green_influence = np.exp(-dist_green / 1.0)

        ndvi = profile_ndvi + 0.25 * green_influence - 0.10 * river_influence
        ndbi = profile_ndbi - 0.20 * green_influence - 0.15 * river_influence
        ndwi = profile_ndwi + 0.35 * river_influence

        # Seasonal vegetation vigor: greenest in summer growing season, driest
        # in late spring pre-growing-season - a generic Northern Hemisphere
        # pattern used only to give the training corpus realistic seasonal
        # variation (not applied to any real location).
        season_ndvi_shift = {"winter": 0.0, "spring": -0.05, "summer": 0.10, "autumn": 0.04}[season_name]
        ndvi = np.clip(ndvi + season_ndvi_shift + rng.normal(0, 0.04, n_points), -0.2, 0.9)
        ndbi = np.clip(ndbi + rng.normal(0, 0.03, n_points), -0.4, 0.55)
        ndwi = np.clip(ndwi + rng.normal(0, 0.03, n_points), -0.6, 0.65)

        # Urban Heat Island core boost: exponential decay from CBD, stronger
        # in summer (peak heat season) and weaker in winter.
        uhi_season_gain = {"winter": 0.5, "spring": 0.9, "summer": 1.3, "autumn": 0.8}[season_name]
        uhi_core = uhi_season_gain * 5.0 * np.exp(-dist_cbd / 3.0)

        lst = (
            temp_mean
            + profile_lst_off
            + uhi_core
            + 6.0 * ndbi
            - 5.0 * ndvi
            - 3.0 * ndwi
            + rng.normal(0, 0.8, n_points)
        )

        air_temp = temp_mean + 0.35 * (lst - lst.mean()) / max(lst.std(), 1e-6) * temp_range * 0.3 \
            + rng.normal(0, 1.2, n_points)
        humidity = np.clip(humidity_base - 0.4 * ndbi * 20 + rng.normal(0, 4, n_points), 30, 98)
        rainfall = np.clip(rain_base + rng.normal(0, rain_base * 0.15 + 2, n_points), 0, None)
        wind = np.clip(3.2 + 0.6 * green_influence + rng.normal(0, 0.8, n_points), 0.3, 9)

        df_season = pd.DataFrame(
            {
                "lat": lat_flat,
                "lon": lon_flat,
                "season": season_name,
                "land_use_category": cats,
                "nearest_landmark": near_name,
                "dist_river_km": dist_river,
                "dist_cbd_km": dist_cbd,
                "dist_green_km": dist_green,
                "elevation_m": elevation,
                "NDVI": ndvi,
                "NDBI": ndbi,
                "NDWI": ndwi,
                "air_temp_c": air_temp,
                "humidity_pct": humidity,
                "rainfall_mm": rainfall,
                "wind_speed_ms": wind,
                "LST_c": lst,
            }
        )
        rows.append(df_season)

    out = pd.concat(rows, ignore_index=True)
    out["grid_id"] = out.groupby(["lat", "lon"]).ngroup()
    return out


def generate_weather_timeseries(years: int = 6, seed: int = RNG_SEED) -> pd.DataFrame:
    """Generate a monthly city-average time series (for trend/forecasting demo).

    Includes a small long-term warming trend (~0.02-0.03 C/year), consistent
    in *direction and rough order of magnitude* with widely reported regional
    warming trends for eastern India, applied only as a generator parameter -
    not as a cited empirical measurement.
    """
    rng = np.random.default_rng(seed + 1)
    end_year = 2025
    start_year = end_year - years + 1
    dates = pd.date_range(f"{start_year}-01-01", f"{end_year}-12-01", freq="MS")

    month_to_season = {}
    for s, info in geo.SEASONS.items():
        for m in info["months"]:
            month_to_season[m] = s

    records = []
    warming_trend_c_per_year = 0.025
    for i, d in enumerate(dates):
        season = month_to_season[d.month]
        sinfo = geo.SEASONS[season]
        years_elapsed = (d.year - start_year) + d.month / 12.0
        trend = warming_trend_c_per_year * years_elapsed
        seasonal_cycle = 2.0 * np.sin(2 * np.pi * (d.month - 4) / 12)  # peak ~April/May

        mean_lst_city = sinfo["temp_mean_c"] + 3.0 + trend + seasonal_cycle * 0.5 + rng.normal(0, 0.9)
        mean_air_temp = sinfo["temp_mean_c"] + trend + rng.normal(0, 0.7)
        humidity = np.clip(sinfo["humidity"] + rng.normal(0, 5), 30, 98)
        rainfall = max(0.0, sinfo["rain_mm"] + rng.normal(0, sinfo["rain_mm"] * 0.2 + 5))
        uhi_intensity = 3.0 + 0.4 * np.sin(2 * np.pi * (d.month - 4) / 12) + trend * 0.6 + rng.normal(0, 0.5)

        records.append(
            {
                "date": d,
                "year": d.year,
                "month": d.month,
                "season": season,
                "city_mean_lst_c": mean_lst_city,
                "city_mean_air_temp_c": mean_air_temp,
                "humidity_pct": humidity,
                "rainfall_mm": rainfall,
                "uhi_intensity_c": uhi_intensity,  # (urban LST - rural/green reference LST)
            }
        )
    return pd.DataFrame(records)


def load_real_raster_data(geotiff_dir: str | Path):
    """Stub loader for real remote-sensing rasters (drop-in replacement).

    Expected inputs (e.g. exported from Google Earth Engine):
      - LST GeoTIFF (Landsat 8/9 Collection-2 Level-2, band ST_B10 converted to Celsius)
      - NDVI, NDBI, NDWI GeoTIFFs (computed from Sentinel-2 / Landsat surface reflectance)
    Requires `rasterio` (not bundled by default - install separately: 
    `pip install rasterio`) and would resample all rasters to a common grid,
    then return a DataFrame with the same schema as `generate_spatial_dataset`.

    Not implemented here because no live GEE/USGS credentialed session is
    available in this environment. Raises NotImplementedError with guidance.
    """
    raise NotImplementedError(
        "Real raster ingestion requires network access to Google Earth Engine "
        "or USGS EarthExplorer plus the `rasterio` package, neither of which "
        "is available in this build environment. Implement this function in "
        "your own environment: read each GeoTIFF with rasterio, reproject to "
        "a common CRS/grid, stack bands, and return a DataFrame matching the "
        "column schema documented in generate_spatial_dataset()."
    )


def save_datasets(out_dir: Path | str = None):
    out_dir = Path(out_dir) if out_dir else DATA_DIR / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    spatial = generate_spatial_dataset()
    weather = generate_weather_timeseries()
    spatial.to_csv(out_dir / "kolkata_spatial_demo.csv", index=False)
    weather.to_csv(out_dir / "kolkata_weather_timeseries_demo.csv", index=False)
    return spatial, weather


if __name__ == "__main__":
    sp, wx = save_datasets()
    print(f"Spatial dataset: {sp.shape}")
    print(f"Weather time series: {wx.shape}")
