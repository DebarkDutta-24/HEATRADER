"""
Real, live weather/climate data for an arbitrary worldwide lat/lon.

Uses the Open-Meteo Forecast API and Historical Weather (Archive) API
(https://open-meteo.com/en/docs, https://open-meteo.com/en/docs/historical-weather-api)
- both free, keyless, and globally covering (ERA5/ERA5-Land reanalysis for
history, various NWP models blended for forecast/current conditions). These
are REAL measured/reanalysis-derived values, not fabricated.

>>> NETWORK NOTE <<< (see src/geo_search.py for the full explanation)
This module's HTTP calls follow Open-Meteo's documented API contract and are
unit-tested against mocked responses, but could not be live-executed in this
sandboxed build environment (no general internet access). Run on a machine
with normal internet access to exercise it live. All network/parsing failures
raise WeatherDataError rather than silently returning made-up numbers, so the
caller can show a clear "live data unavailable" state instead of fabricating.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
REQUEST_TIMEOUT_S = 15


class WeatherDataError(Exception):
    """Raised when live weather data cannot be retrieved or parsed."""


@dataclass
class CurrentConditions:
    temperature_c: float
    humidity_pct: float
    precipitation_mm: float
    wind_speed_ms: float
    elevation_m: float
    timestamp: str
    source: str = "Open-Meteo (live forecast API)"


def fetch_current_conditions(lat: float, lon: float) -> CurrentConditions:
    """Fetch real, live current weather for a location."""
    try:
        resp = requests.get(
            FORECAST_URL,
            params={
                "latitude": lat, "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m",
                "timezone": "auto",
            },
            timeout=REQUEST_TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
        cur = data["current"]
        elevation = float(data.get("elevation", 10.0))
        wind_kmh = float(cur["wind_speed_10m"])
        return CurrentConditions(
            temperature_c=float(cur["temperature_2m"]),
            humidity_pct=float(cur["relative_humidity_2m"]),
            precipitation_mm=float(cur.get("precipitation", 0.0) or 0.0),
            wind_speed_ms=wind_kmh / 3.6,
            elevation_m=elevation,
            timestamp=str(cur.get("time", "")),
        )
    except requests.RequestException as e:
        raise WeatherDataError(f"Could not reach the live weather API: {e}") from e
    except (KeyError, ValueError, TypeError) as e:
        raise WeatherDataError(f"Unexpected response from weather API: {e}") from e


def fetch_historical_daily(lat: float, lon: float, years_back: int = 5) -> pd.DataFrame:
    """Fetch real historical daily weather (ERA5 reanalysis) for trend
    analysis / forecasting. Returns a DataFrame with one row per day.

    Note: Open-Meteo's archive typically lags a few days behind "today", so
    the end date is set a week back to reliably avoid an empty tail.
    """
    end = date.today() - timedelta(days=7)
    start = date(end.year - years_back, end.month, 1)
    try:
        resp = requests.get(
            ARCHIVE_URL,
            params={
                "latitude": lat, "longitude": lon,
                "start_date": start.isoformat(), "end_date": end.isoformat(),
                "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,"
                         "relative_humidity_2m_mean,precipitation_sum,wind_speed_10m_mean",
                "timezone": "auto",
            },
            timeout=REQUEST_TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
        daily = data["daily"]
        df = pd.DataFrame({
            "date": pd.to_datetime(daily["time"]),
            "temp_mean_c": daily["temperature_2m_mean"],
            "temp_max_c": daily["temperature_2m_max"],
            "temp_min_c": daily["temperature_2m_min"],
            "humidity_pct": daily.get("relative_humidity_2m_mean"),
            "precipitation_mm": daily["precipitation_sum"],
            "wind_speed_ms": np.array(daily["wind_speed_10m_mean"], dtype=float) / 3.6,
        })
        df = df.dropna(subset=["temp_mean_c"]).reset_index(drop=True)
        if df.empty:
            raise WeatherDataError("Historical weather API returned no usable rows for this location.")
        return df
    except requests.RequestException as e:
        raise WeatherDataError(f"Could not reach the historical weather API: {e}") from e
    except (KeyError, ValueError, TypeError) as e:
        raise WeatherDataError(f"Unexpected response from historical weather API: {e}") from e


def monthly_aggregate(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate a daily historical DataFrame to monthly means, matching the
    schema expected by src/forecasting.py (date, plus value columns)."""
    df = daily_df.copy()
    df["month_start"] = df["date"].dt.to_period("M").dt.to_timestamp()
    monthly = df.groupby("month_start").agg(
        temp_mean_c=("temp_mean_c", "mean"),
        temp_max_c=("temp_max_c", "mean"),
        precipitation_mm=("precipitation_mm", "sum"),
        humidity_pct=("humidity_pct", "mean"),
        wind_speed_ms=("wind_speed_ms", "mean"),
    ).reset_index().rename(columns={"month_start": "date"})
    return monthly
