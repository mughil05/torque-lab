"""Load a compatible local analysis bundle or reproduce it from the pinned source."""
from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import cast

import joblib
import pandas as pd
import sklearn

from torquelab_ml import (
    ARTIFACTS,
    DATABASE,
    DataIngestionError,
    original_training_partition,
    input_support,
    run_analysis,
    save_cross_validation,
    save_group_conformal_artifacts,
)
from .context import AnalysisBundle


class ArtifactLoadError(RuntimeError):
    """Saved analysis data are unreadable or cannot be reproduced."""


class ArtifactCompatibilityError(ArtifactLoadError):
    """Saved estimators were created with an incompatible runtime."""


def _shap_cache_context(data: pd.DataFrame, model_path: Path) -> dict[str, object]:
    training = original_training_partition(data)
    background = training.sort_values("car_id", kind="mergesort").sample(
        n=min(100, len(training)), random_state=42
    )[["power_hp", "torque_nm", "weight_kg", "power_hp_per_1000kg",
       "torque_nm_per_1000kg", "drivetrain"]].reset_index(drop=True)
    background_hash = hashlib.sha256(
        pd.util.hash_pandas_object(background, index=True).values.tobytes()
    ).hexdigest()
    return {
        "shap_background": background,
        "shap_model_key": str(model_path.stat().st_mtime_ns),
        "shap_background_key": background_hash,
    }


def _load_saved_analysis(artifact_dir: Path) -> AnalysisBundle | None:
    paths = {
        "models": artifact_dir / "models.joblib",
        "metrics": artifact_dir / "model_metrics.csv",
        "ablation": artifact_dir / "feature_ablation.csv",
        "importance": artifact_dir / "feature_importance.csv",
        "predictions": artifact_dir / "holdout_predictions.csv",
        "data": artifact_dir / "clean_dataset.csv",
        "manifest": artifact_dir / "run_manifest.json",
    }
    if not all(path.is_file() for path in paths.values()):
        return None

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    saved_version = manifest.get("runtime", {}).get("scikit_learn")
    if saved_version and saved_version != sklearn.__version__:
        raise ArtifactCompatibilityError(
            f"These model artifacts were created with scikit-learn {saved_version}, "
            f"but this app is running scikit-learn {sklearn.__version__}."
        )

    data = pd.read_csv(paths["data"])
    saved_support = manifest.get("training_input_support", {})
    if "joint" not in saved_support:
        saved_support = input_support(original_training_partition(data))
    predictions = pd.read_csv(paths["predictions"])
    if "power_hp" not in predictions:
        extra = data[["car_id", "power_hp", "torque_nm", "weight_kg"]]
        predictions = predictions.merge(extra, on="car_id", how="left", validate="one_to_one")

    cv_names = (
        "cross_validation_folds.csv", "cross_validation_summary.csv",
        "cross_validation_manifest.json",
    )
    if not all((artifact_dir / name).is_file() for name in cv_names):
        save_cross_validation(data, artifact_dir)
    calibration_names = (
        "calibration_rf.joblib", "calibration_residuals.csv",
        "calibrated_holdout_intervals.csv", "calibration_manifest.json",
    )
    if not all((artifact_dir / name).is_file() for name in calibration_names):
        save_group_conformal_artifacts(data, artifact_dir)

    try:
        models = joblib.load(paths["models"])
        calibration_model = joblib.load(artifact_dir / "calibration_rf.joblib")
    except (AttributeError, ImportError, ModuleNotFoundError, OSError, pickle.UnpicklingError, ValueError) as exc:
        raise ArtifactCompatibilityError(
            f"Could not deserialize saved models ({type(exc).__name__}: {exc}). "
            "Regenerate artifacts with the project's pinned runtime."
        ) from exc

    analysis = {
        "demo_mode": False,
        "models": models,
        "metrics": pd.read_csv(paths["metrics"]),
        "ablation": pd.read_csv(paths["ablation"]),
        "importance": pd.read_csv(paths["importance"]),
        "predictions": predictions,
        "data": data,
        "cv_summary": pd.read_csv(artifact_dir / "cross_validation_summary.csv"),
        "cv_folds": pd.read_csv(artifact_dir / "cross_validation_folds.csv"),
        "cv_manifest": json.loads((artifact_dir / "cross_validation_manifest.json").read_text()),
        "manifest": manifest,
        "split": manifest["split"],
        "input_support": saved_support,
        "calibration_model": calibration_model,
        "calibration_residuals": pd.read_csv(artifact_dir / "calibration_residuals.csv")[
            "absolute_residual_s"
        ].to_numpy(),
        "calibration_manifest": json.loads(
            (artifact_dir / "calibration_manifest.json").read_text()
        ),
    }
    benchmark_names = {
        "benchmark_summary": "benchmark_summary.csv",
        "benchmark_paired": "benchmark_paired_comparisons.csv",
        "benchmark_residuals": "benchmark_residual_subgroups.csv",
        "benchmark_ablation": "benchmark_ablation.csv",
        "benchmark_intervals": "benchmark_intervals.csv",
        "benchmark_interval_methods": "benchmark_interval_methods.csv",
        "benchmark_interval_subgroups": "benchmark_interval_subgroups.csv",
        "benchmark_ood": "benchmark_ood_summary.csv",
    }
    if all((artifact_dir / name).is_file() for name in benchmark_names.values()):
        for key, name in benchmark_names.items():
            analysis[key] = pd.read_csv(artifact_dir / name)
        manifest_path = artifact_dir / "benchmark_manifest.json"
        analysis["benchmark_manifest"] = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        interval_manifest = analysis["benchmark_manifest"].get("interval_summary", {})
        analysis["benchmark_interval_summary"] = interval_manifest
        shap_path = artifact_dir / "benchmark_shap_importance.csv"
        analysis["benchmark_shap"] = pd.read_csv(shap_path) if shap_path.exists() else pd.DataFrame()
    analysis.update(_shap_cache_context(data, paths["models"]))
    return cast(AnalysisBundle, analysis)


def load_analysis(
    artifact_dir: Path = ARTIFACTS,
    database: Path = DATABASE,
) -> AnalysisBundle:
    """Return validated saved artifacts, rebuilding when the core bundle is absent."""
    try:
        saved = _load_saved_analysis(artifact_dir)
        if saved is not None:
            return saved
        fresh = run_analysis(database, artifact_dir)
        fresh.update(_shap_cache_context(fresh["data"], artifact_dir / "models.joblib"))
        return cast(AnalysisBundle, fresh)
    except ArtifactLoadError:
        raise
    except (DataIngestionError, OSError, ValueError, KeyError, TypeError, pd.errors.ParserError) as exc:
        raise ArtifactLoadError(f"Could not load TorqueLab analysis: {exc}") from exc
