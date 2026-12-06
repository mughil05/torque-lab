"""TorqueLab's stable analysis API, implemented across focused modules."""
from .artifacts import run_analysis
from .calibration import (
    conformal_quantile,
    group_conformal_calibration,
    predict_with_conformal_interval,
    prediction_interval,
    save_group_conformal_artifacts,
)
from .config import (
    ARTIFACTS,
    BOUNDS,
    CATEGORICAL_FEATURES,
    CONFIG,
    DATABASE,
    EXPANDED_FEATURES,
    LBFT_TO_NM,
    LB_TO_KG,
    NUMERIC_FEATURES,
    ROOT,
    SEED,
    TARGET,
    VALID_DRIVETRAINS,
    ProjectConfig,
)
from .evaluation import grouped_cross_validation, model_error_diagnostics, save_cross_validation
from .explainability import (
    create_shap_explainer,
    explain_rf_prediction,
    safe_explain_rf_prediction,
)
from .features import prediction_frame
from .inference import (
    input_support,
    input_reliability,
    leaderboard,
    out_of_distribution_features,
    predict_vehicle,
    tune_vehicle,
)
from .models import _linear_pipeline, _random_forest_pipeline
from .peers import comparable_vehicles, peer_performance_summary
from .source import DataIngestionError, _family_key, _number, _torque_lb_ft, prepare_dataset
from .training import _metrics, evaluate_models, original_training_partition

__all__ = [
    "ARTIFACTS", "BOUNDS", "CATEGORICAL_FEATURES", "CONFIG", "DATABASE",
    "DataIngestionError", "EXPANDED_FEATURES", "LBFT_TO_NM", "LB_TO_KG",
    "NUMERIC_FEATURES", "ProjectConfig", "ROOT", "SEED", "TARGET",
    "VALID_DRIVETRAINS", "_family_key", "_linear_pipeline", "_metrics",
    "_number", "_random_forest_pipeline", "_torque_lb_ft", "conformal_quantile",
    "create_shap_explainer", "evaluate_models", "explain_rf_prediction",
    "group_conformal_calibration", "grouped_cross_validation", "input_support",
    "leaderboard", "model_error_diagnostics", "original_training_partition",
    "out_of_distribution_features", "predict_vehicle", "predict_with_conformal_interval",
    "prediction_frame", "prediction_interval", "prepare_dataset", "run_analysis",
    "safe_explain_rf_prediction", "save_cross_validation", "save_group_conformal_artifacts",
    "tune_vehicle", "input_reliability", "comparable_vehicles", "peer_performance_summary",
]
