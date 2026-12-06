"""Optional TreeSHAP explanation of the saved production Random Forest."""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from .config import EXPANDED_FEATURES


def create_shap_explainer(model: Any, background: pd.DataFrame) -> Any:
    """Build TreeSHAP for the forest inside the existing preprocessing pipeline."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"shap(?:\..*)?")
        import shap

    preprocess = model.named_steps["preprocess"]
    forest = model.named_steps["regressor"]
    transformed_background = preprocess.transform(background[EXPANDED_FEATURES])
    return shap.TreeExplainer(
        forest, data=transformed_background,
        feature_perturbation="interventional", model_output="raw",
    )

def explain_rf_prediction(
    model: Any, row: pd.DataFrame, background: pd.DataFrame, explainer: Any = None
) -> dict[str, Any]:
    """Explain the pipeline's RF output in seconds with transformed feature names."""
    preprocess = model.named_steps["preprocess"]
    transformed = preprocess.transform(row[EXPANDED_FEATURES])
    explainer = explainer or create_shap_explainer(model, background)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"shap(?:\..*)?")
        values = np.asarray(explainer.shap_values(transformed), dtype=float)
    if values.ndim == 3:
        values = values[0]
    if values.ndim == 2:
        values = values[0]
    contribution = values.reshape(-1)
    names = list(preprocess.get_feature_names_out())
    if len(names) != len(contribution):
        raise ValueError("SHAP feature names do not match transformed model inputs")
    base_values = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    baseline = float(base_values[0])
    prediction = float(model.predict(row[EXPANDED_FEATURES])[0])
    reconstructed = baseline + float(contribution.sum())
    # TreeSHAP's interventional explainer can accumulate small float32
    # rounding error through the one-hot transformed forest input.
    if not np.isclose(reconstructed, prediction, rtol=2e-5, atol=2e-4):
        raise ValueError(f"SHAP contributions do not reconcile: {reconstructed:.6f} vs {prediction:.6f} s")
    display_names = [name.replace("numeric__", "").replace("categorical__drivetrain_", "Drivetrain ") for name in names]
    return {
        "baseline_s": baseline, "prediction_s": prediction,
        "feature_names": display_names, "contributions_s": contribution,
        "reconstructed_s": reconstructed,
    }

def safe_explain_rf_prediction(
    model: Any, row: pd.DataFrame, background: pd.DataFrame, explainer: Any = None
) -> tuple[dict[str, Any] | None, str | None]:
    """Return an optional explanation failure as data so prediction UI can continue."""
    try:
        return explain_rf_prediction(model, row, background, explainer), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
