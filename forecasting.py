"""
Future forecasting module.

Uses the monthly city-level weather/LST time series to forecast future
Land Surface Temperature and UHI intensity trends (e.g. next 24-60 months)
using Holt-Winters exponential smoothing (statsmodels) - a standard,
interpretable method well suited to a short monthly series with clear
seasonality, and a good baseline before reaching for heavier models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def forecast_series(ts: pd.DataFrame, value_col: str, periods: int = 36,
                     seasonal_periods: int = 12, date_col: str = "date"):
    """Fit Holt-Winters (additive trend + seasonality) and forecast forward.

    Returns a DataFrame with historical + forecast rows and a `kind` column
    ('history' / 'forecast'), plus 90% prediction interval columns computed
    from residual standard deviation (a simple, transparent approximation).
    """
    series = ts.set_index(date_col)[value_col].asfreq("MS")
    series = series.interpolate()

    model = ExponentialSmoothing(
        series, trend="add", seasonal="add", seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    fit = model.fit(optimized=True)

    fitted_vals = fit.fittedvalues
    resid_std = float(np.std(series.values - fitted_vals.values))

    future_index = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=periods, freq="MS")
    forecast_vals = fit.forecast(periods)

    hist_df = pd.DataFrame({
        "date": series.index, "value": series.values, "kind": "history",
        "lower": np.nan, "upper": np.nan,
    })
    z = 1.645  # ~90% interval
    growing_std = resid_std * np.sqrt(1 + np.arange(1, periods + 1) / seasonal_periods)
    fc_df = pd.DataFrame({
        "date": future_index, "value": forecast_vals.values, "kind": "forecast",
        "lower": forecast_vals.values - z * growing_std,
        "upper": forecast_vals.values + z * growing_std,
    })
    combined = pd.concat([hist_df, fc_df], ignore_index=True)
    combined.attrs["model_summary"] = {
        "method": "Holt-Winters additive trend+seasonality",
        "residual_std_c": round(resid_std, 3),
        "aic": round(float(fit.aic), 1) if hasattr(fit, "aic") else None,
    }
    return combined, fit


def summarize_trend(combined: pd.DataFrame, years: int = 5):
    """Estimate implied linear warming rate (C/decade) from the forecast."""
    hist = combined[combined["kind"] == "history"].copy()
    hist["t"] = np.arange(len(hist))
    slope = np.polyfit(hist["t"], hist["value"], 1)[0]  # per month
    c_per_decade = slope * 120
    return {
        "monthly_slope_c": round(float(slope), 5),
        "implied_c_per_decade": round(float(c_per_decade), 3),
    }
