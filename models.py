"""
Model training and comparison module.

Regression task : predict LST_c (continuous Land Surface Temperature)
Classification task: predict heat_risk (Low/Moderate/High/Severe)

Trains several standard models per task, evaluates with appropriate metrics,
and returns a comparison table + the fitted best model (by held-out metric).
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report,
)
from xgboost import XGBRegressor, XGBClassifier

MODELS_DIR = Path(__file__).resolve().parent.parent / "outputs" / "models"


# ----------------------------- Regression -----------------------------

REGRESSION_MODELS = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.08, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.9,
                             colsample_bytree=0.9, random_state=42, n_jobs=-1, verbosity=0),
}


def train_regression_models(X_train, y_train, X_test, y_test, models: dict = None, scale: bool = True):
    models = models or REGRESSION_MODELS
    results = []
    fitted = {}
    scaler = StandardScaler().fit(X_train) if scale else None

    for name, model in models.items():
        t0 = time.time()
        needs_scale = scale and name in ("Linear Regression", "Ridge Regression", "SVR")
        Xtr = scaler.transform(X_train) if needs_scale else X_train
        Xte = scaler.transform(X_test) if needs_scale else X_test

        model.fit(Xtr, y_train)
        preds = model.predict(Xte)
        train_time = time.time() - t0

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        results.append({
            "model": name, "MAE_C": round(mae, 3), "RMSE_C": round(rmse, 3),
            "R2": round(r2, 4), "train_time_s": round(train_time, 2),
        })
        fitted[name] = (model, scaler if needs_scale else None)

    results_df = pd.DataFrame(results).sort_values("RMSE_C").reset_index(drop=True)
    best_name = results_df.iloc[0]["model"]
    return results_df, fitted, best_name


# --------------------------- Classification ---------------------------

CLASSIFICATION_MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08, subsample=0.9,
                              colsample_bytree=0.9, random_state=42, n_jobs=-1,
                              eval_metric="mlogloss", verbosity=0),
}


def train_classification_models(X_train, y_train, X_test, y_test, models: dict = None, scale: bool = True):
    models = models or CLASSIFICATION_MODELS
    results = []
    fitted = {}
    scaler = StandardScaler().fit(X_train) if scale else None

    # Encode labels to ints for xgboost while keeping category order.
    categories = list(y_train.cat.categories) if hasattr(y_train, "cat") else sorted(y_train.unique())
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    y_train_enc = y_train.map(cat_to_idx)
    y_test_enc = y_test.map(cat_to_idx)

    for name, model in models.items():
        t0 = time.time()
        needs_scale = scale and name == "Logistic Regression"
        Xtr = scaler.transform(X_train) if needs_scale else X_train
        Xte = scaler.transform(X_test) if needs_scale else X_test

        model.fit(Xtr, y_train_enc)
        preds = model.predict(Xte)
        train_time = time.time() - t0

        acc = accuracy_score(y_test_enc, preds)
        f1 = f1_score(y_test_enc, preds, average="macro")
        prec = precision_score(y_test_enc, preds, average="macro", zero_division=0)
        rec = recall_score(y_test_enc, preds, average="macro", zero_division=0)

        results.append({
            "model": name, "Accuracy": round(acc, 4), "F1_macro": round(f1, 4),
            "Precision_macro": round(prec, 4), "Recall_macro": round(rec, 4),
            "train_time_s": round(train_time, 2),
        })
        fitted[name] = (model, scaler if needs_scale else None, cat_to_idx)

    results_df = pd.DataFrame(results).sort_values("F1_macro", ascending=False).reset_index(drop=True)
    best_name = results_df.iloc[0]["model"]
    return results_df, fitted, best_name, categories


def confusion_matrix_df(y_true_enc, y_pred_enc, categories):
    cm = confusion_matrix(y_true_enc, y_pred_enc)
    return pd.DataFrame(cm, index=categories, columns=categories)


def save_model(obj, name: str):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.joblib"
    joblib.dump(obj, path)
    return path


def load_model(name: str):
    path = MODELS_DIR / f"{name}.joblib"
    return joblib.load(path)
