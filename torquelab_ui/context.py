"""Typed data contract passed from the analysis loader to workspace renderers."""
from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
import pandas as pd


class AnalysisBundle(TypedDict):
    demo_mode: bool
    models: dict[str, Any]
    metrics: pd.DataFrame
    ablation: pd.DataFrame
    importance: pd.DataFrame
    predictions: pd.DataFrame
    data: pd.DataFrame
    cv_summary: pd.DataFrame
    cv_folds: pd.DataFrame
    cv_manifest: dict[str, Any]
    manifest: dict[str, Any]
    split: dict[str, Any]
    input_support: dict[str, Any]
    calibration_model: Any
    calibration_residuals: np.ndarray
    calibration_manifest: dict[str, Any]
    shap_background: pd.DataFrame
    shap_model_key: str
    shap_background_key: str
