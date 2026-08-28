"""
SHAP-based explainability for the best regression / classification models.

Provides:
  - global feature importance (mean |SHAP value|)
  - SHAP summary plot (beeswarm) as a matplotlib figure
  - per-instance local explanation (waterfall-style values)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def get_tree_explainer(model, X_background: pd.DataFrame):
    """Return a SHAP TreeExplainer for tree-based models (RF, GBM, XGBoost)."""
    return shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")


def compute_shap_values(model, X: pd.DataFrame, max_samples: int = 800):
    """Compute SHAP values for up to `max_samples` rows (for speed)."""
    if len(X) > max_samples:
        X_sample = X.sample(max_samples, random_state=42)
    else:
        X_sample = X
    explainer = get_tree_explainer(model, X_sample)
    shap_values = explainer(X_sample)
    return explainer, shap_values, X_sample


def global_importance_table(shap_values, feature_names) -> pd.DataFrame:
    values = shap_values.values
    if values.ndim == 3:  # multiclass: (n, features, classes)
        mean_abs = np.mean(np.abs(values), axis=(0, 2))
    else:
        mean_abs = np.mean(np.abs(values), axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def plot_summary(shap_values, X_sample, max_display: int = 15, class_index: int | None = None):
    fig = plt.figure(figsize=(8, 6))
    vals = shap_values
    if hasattr(shap_values, "values") and shap_values.values.ndim == 3 and class_index is not None:
        vals = shap.Explanation(
            values=shap_values.values[:, :, class_index],
            base_values=shap_values.base_values[:, class_index],
            data=shap_values.data,
            feature_names=shap_values.feature_names,
        )
    shap.summary_plot(vals, X_sample, max_display=max_display, show=False)
    plt.tight_layout()
    return fig


def plot_bar_importance(importance_df: pd.DataFrame, top_n: int = 15):
    fig, ax = plt.subplots(figsize=(7, 6))
    top = importance_df.head(top_n).iloc[::-1]
    ax.barh(top["feature"], top["mean_abs_shap"], color="#e05d44")
    ax.set_xlabel("Mean |SHAP value| (impact on model output)")
    ax.set_title("Global Feature Importance (SHAP)")
    plt.tight_layout()
    return fig


def local_explanation_table(shap_values, feature_names, row_index: int = 0, top_n: int = 10) -> pd.DataFrame:
    """Signed per-feature SHAP contributions for a single prediction (e.g. one
    real-world location), sorted by absolute impact - the basis for both the
    local explanation bar chart and the plain-language recommendation text."""
    values = shap_values.values
    if values.ndim == 3:
        row_vals = values[row_index].mean(axis=1)
    else:
        row_vals = values[row_index]
    df = pd.DataFrame({"feature": feature_names, "shap_value": row_vals})
    df["abs_value"] = df["shap_value"].abs()
    return df.sort_values("abs_value", ascending=False).head(top_n).drop(columns="abs_value").reset_index(drop=True)


def plot_local_explanation(local_df: pd.DataFrame, title: str = "Why this prediction? (local SHAP contribution)"):
    """Signed horizontal bar chart for a single location's prediction: bars
    pushing the prediction UP (warmer) in red, DOWN (cooler) in blue."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    d = local_df.iloc[::-1]
    colors = ["#e31a1c" if v > 0 else "#2c7fb8" for v in d["shap_value"]]
    ax.barh(d["feature"], d["shap_value"], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP contribution to predicted LST (°C)")
    ax.set_title(title)
    plt.tight_layout()
    return fig
