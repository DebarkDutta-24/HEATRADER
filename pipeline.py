"""
End-to-end pipeline orchestration: generate data -> engineer features ->
train & compare models -> save best regressor/classifier + metrics to disk.

Run directly:  python -m src.pipeline
Used by the Streamlit dashboard (via cached loader) and by tests.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import pandas as pd

from . import data_generation as dg
from . import feature_engineering as fe
from . import models as mdl

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW = BASE_DIR / "data" / "raw"
DATA_PROCESSED = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "outputs" / "models"


def build_all(force_regenerate_data: bool = False, grid_n: int = 55):
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    spatial_path = DATA_RAW / "kolkata_spatial_demo.csv"
    weather_path = DATA_RAW / "kolkata_weather_timeseries_demo.csv"

    if force_regenerate_data or not spatial_path.exists():
        spatial_raw = dg.generate_spatial_dataset(grid_n=grid_n)
        spatial_raw.to_csv(spatial_path, index=False)
    else:
        spatial_raw = pd.read_csv(spatial_path)

    if force_regenerate_data or not weather_path.exists():
        weather = dg.generate_weather_timeseries()
        weather.to_csv(weather_path, index=False)
    else:
        weather = pd.read_csv(weather_path, parse_dates=["date"])

    model_df, feature_cols = fe.build_model_table(spatial_raw)
    model_df.to_parquet(DATA_PROCESSED / "model_table.parquet", index=False) \
        if _has_parquet_engine() else model_df.to_csv(DATA_PROCESSED / "model_table.csv", index=False)

    ref_stats = fe.compute_reference_stats(spatial_raw)
    with open(MODELS_DIR / "reference_stats.json", "w") as f:
        json.dump(ref_stats, f, indent=2)

    # ---- Regression ----
    Xtr, Xte, ytr, yte = fe.split_data(model_df, feature_cols, "LST_c")
    reg_results, reg_fitted, reg_best_name = mdl.train_regression_models(Xtr, ytr, Xte, yte)
    reg_best_model, reg_best_scaler = reg_fitted[reg_best_name]

    joblib.dump({"model": reg_best_model, "scaler": reg_best_scaler, "features": feature_cols,
                 "name": reg_best_name}, MODELS_DIR / "best_regressor.joblib")
    reg_results.to_csv(MODELS_DIR / "regression_comparison.csv", index=False)

    # ---- Classification ----
    Xtr2, Xte2, ytr2, yte2 = fe.split_data(model_df, feature_cols, "heat_risk", stratify_col="heat_risk")
    clf_results, clf_fitted, clf_best_name, categories = mdl.train_classification_models(Xtr2, ytr2, Xte2, yte2)
    clf_best_model, clf_best_scaler, cat_to_idx = clf_fitted[clf_best_name]

    joblib.dump({"model": clf_best_model, "scaler": clf_best_scaler, "features": feature_cols,
                 "name": clf_best_name, "categories": categories, "cat_to_idx": cat_to_idx},
                MODELS_DIR / "best_classifier.joblib")
    clf_results.to_csv(MODELS_DIR / "classification_comparison.csv", index=False)

    meta = {
        "n_rows": len(model_df),
        "n_features": len(feature_cols),
        "best_regressor": reg_best_name,
        "best_regressor_rmse": float(reg_results.iloc[0]["RMSE_C"]),
        "best_regressor_r2": float(reg_results.iloc[0]["R2"]),
        "best_classifier": clf_best_name,
        "best_classifier_accuracy": float(clf_results.iloc[0]["Accuracy"]),
        "best_classifier_f1": float(clf_results.iloc[0]["F1_macro"]),
    }
    with open(MODELS_DIR / "run_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    return {
        "spatial_raw": spatial_raw, "weather": weather, "model_df": model_df,
        "feature_cols": feature_cols, "reg_results": reg_results, "clf_results": clf_results,
        "meta": meta, "ref_stats": ref_stats,
    }


def _has_parquet_engine():
    try:
        import pyarrow  # noqa
        return True
    except ImportError:
        try:
            import fastparquet  # noqa
            return True
        except ImportError:
            return False


if __name__ == "__main__":
    out = build_all(force_regenerate_data=True)
    print(json.dumps(out["meta"], indent=2))
