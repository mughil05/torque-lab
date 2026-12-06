"""Persist the reproducible local analysis bundle and provenance manifest."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import joblib
import sklearn

from .calibration import save_group_conformal_artifacts
from .config import ARTIFACTS, DATABASE, ROOT
from .evaluation import grouped_cross_validation
from .source import prepare_dataset
from .training import evaluate_models


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def run_analysis(database: Path = DATABASE, output_dir: Path = ARTIFACTS) -> dict[str, Any]:
    data, exclusions = prepare_dataset(database)
    results = evaluate_models(data)
    cv_folds, cv_result = grouped_cross_validation(data)
    calibration_result = save_group_conformal_artifacts(data, output_dir, coverage=0.90)
    output_dir.mkdir(parents=True, exist_ok=True)
    # These outputs contain derived vehicle data and are deliberately local;
    # Dataset A's compiled-data redistribution rights have not been cleared.
    data.to_csv(output_dir / "clean_dataset.csv", index=False)
    results["metrics"].to_csv(output_dir / "model_metrics.csv", index=False)
    results["ablation"].to_csv(output_dir / "feature_ablation.csv", index=False)
    results["importance"].to_csv(output_dir / "feature_importance.csv", index=False)
    results["predictions"].to_csv(output_dir / "holdout_predictions.csv", index=False)
    manifest = {
        "runtime": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
        },
        "dataset_path": str(database.relative_to(ROOT)) if database.is_relative_to(ROOT) else str(database),
        "dataset_sha256": _sha256(database),
        "preparation": exclusions,
        "split": results["split"],
        "training_input_support": results["input_support"],
        "models": results["metrics"].to_dict(orient="records"),
        "generated_artifacts": [
            "clean_dataset.csv", "model_metrics.csv", "feature_ablation.csv",
            "feature_importance.csv", "holdout_predictions.csv", "models.joblib",
            "run_manifest.json", "cross_validation_folds.csv",
            "cross_validation_summary.csv", "cross_validation_manifest.json",
            "calibration_rf.joblib", "calibration_residuals.csv",
            "calibrated_holdout_intervals.csv", "calibration_manifest.json",
        ],
        "redistribution": "Derived data are local and excluded from Git; Dataset A's compiled-data rights require review before publication.",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    joblib.dump(results["models"], output_dir / "models.joblib", compress=3)
    cv_folds.to_csv(output_dir / "cross_validation_folds.csv", index=False)
    cv_result["summary"].to_csv(output_dir / "cross_validation_summary.csv", index=False)
    (output_dir / "cross_validation_manifest.json").write_text(json.dumps(cv_result["metadata"], indent=2) + "\n")
    results["data"] = data
    results["exclusions"] = exclusions
    results["manifest"] = manifest
    results["cv_folds"] = cv_folds
    results["cv_summary"] = cv_result["summary"]
    results["cv_manifest"] = cv_result["metadata"]
    results["calibration_model"] = calibration_result["model"]
    results["calibration_residuals"] = calibration_result["absolute_residuals"]["absolute_residual_s"].to_numpy()
    results["calibration_manifest"] = calibration_result["metadata"]
    return results
