"""Grouped validation, holdout diagnostics, and metric calculations."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from .config import ARTIFACTS, EXPANDED_FEATURES, SEED, TARGET
from .models import _linear_pipeline, _random_forest_pipeline


def _metrics(y_true, prediction) -> dict[str, float]:
    return {
        "MAE (s)": float(mean_absolute_error(y_true, prediction)),
        "RMSE (s)": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "R²": float(r2_score(y_true, prediction)),
    }


def model_error_diagnostics(
    predictions: pd.DataFrame, model: str = "Random forest"
) -> dict[str, Any]:
    """Calculate exploratory diagnostics from held-out prediction records only."""
    frame = predictions.copy()
    frame["predicted_s"] = frame[model].astype(float)
    frame["actual_s"] = frame[TARGET].astype(float)
    frame["residual_s"] = frame["predicted_s"] - frame["actual_s"]
    frame["absolute_error_s"] = frame["residual_s"].abs()
    frame["horsepower_range"] = pd.cut(
        frame["power_hp"], bins=[-np.inf, 150, 250, 400, np.inf],
        labels=["≤150 hp", "151–250 hp", "251–400 hp", ">400 hp"],
    )
    by_drivetrain = frame.groupby("drivetrain", observed=True)["absolute_error_s"].agg(
        ["mean", "count"]
    ).reset_index().rename(columns={"mean": "MAE (s)", "count": "Vehicles"})
    by_horsepower = frame.groupby("horsepower_range", observed=True)["absolute_error_s"].agg(
        ["mean", "count"]
    ).reset_index().rename(columns={"mean": "MAE (s)", "count": "Vehicles"})
    largest = frame.sort_values(
        ["absolute_error_s", "manufacturer", "model", "year", "car_id"],
        ascending=[False, True, True, True, True], kind="mergesort",
    ).head(10)
    identity = ["car_id", "manufacturer", "model", "year", "drivetrain"]
    return {
        "predictions": frame,
        "by_drivetrain": by_drivetrain,
        "by_horsepower": by_horsepower,
        "largest_errors": largest[identity + ["actual_s", "predicted_s", "absolute_error_s"]],
        "residuals": frame["residual_s"],
    }

def grouped_cross_validation(
    data: pd.DataFrame, n_splits: int = 5
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate unchanged model pipelines with grouped folds of the holdout's training partition."""
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_index, holdout_index = next(split.split(data, data[TARGET], groups=data["group_key"]))
    train = data.iloc[train_index].copy()
    holdout = data.iloc[holdout_index]
    assert set(train["group_key"]).isdisjoint(set(holdout["group_key"]))
    splitter = GroupKFold(n_splits=n_splits)
    specs = [
        ("Horsepower baseline", ["power_hp"], _linear_pipeline(["power_hp"])),
        ("Expanded linear regression", EXPANDED_FEATURES, _linear_pipeline(EXPANDED_FEATURES)),
        ("Random forest", EXPANDED_FEATURES, _random_forest_pipeline()),
    ]
    rows = []
    validation_ids = set()
    fold_group_overlaps = []
    for fold, (fit_idx, validation_idx) in enumerate(
        splitter.split(train, train[TARGET], groups=train["group_key"]), start=1
    ):
        fit, validation = train.iloc[fit_idx], train.iloc[validation_idx]
        overlap = len(set(fit["group_key"]) & set(validation["group_key"]))
        fold_group_overlaps.append(overlap)
        assert overlap == 0
        validation_ids.update(validation["car_id"].astype(str))
        for name, features, pipeline in specs:
            pipeline.fit(fit[features], fit[TARGET])
            prediction = pipeline.predict(validation[features])
            rows.append({"Fold": fold, "Model": name, "Validation rows": len(validation),
                         "Validation groups": validation["group_key"].nunique(),
                         **_metrics(validation[TARGET], prediction)})
    fold_metrics = pd.DataFrame(rows)
    summary_rows = []
    for name, group in fold_metrics.groupby("Model", sort=False):
        summary_rows.append({"Model": name, "MAE mean (s)": group["MAE (s)"].mean(),
                             "MAE SD (s)": group["MAE (s)"].std(ddof=1),
                             "RMSE mean (s)": group["RMSE (s)"].mean(),
                             "RMSE SD (s)": group["RMSE (s)"].std(ddof=1),
                             "R² mean": group["R²"].mean(), "R² SD": group["R²"].std(ddof=1)})
    metadata = {
        "n_splits": n_splits, "training_rows": len(train), "holdout_rows": len(holdout),
        "training_groups": int(train["group_key"].nunique()),
        "holdout_groups": int(holdout["group_key"].nunique()),
        "train_holdout_group_overlap": len(set(train["group_key"]) & set(holdout["group_key"])),
        "cv_validation_rows": len(validation_ids),
        "cv_holdout_id_overlap": len(validation_ids & set(holdout["car_id"].astype(str))),
        "fold_group_overlaps": fold_group_overlaps,
        "cv_train_ids": sorted(validation_ids),
        "holdout_ids": sorted(holdout["car_id"].astype(str).tolist()),
    }
    return fold_metrics, {"summary": pd.DataFrame(summary_rows), "metadata": metadata}

def save_cross_validation(data: pd.DataFrame, output_dir: Path = ARTIFACTS) -> dict[str, Any]:
    """Write grouped CV outputs independently of the fixed holdout artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    folds, result = grouped_cross_validation(data)
    folds.to_csv(output_dir / "cross_validation_folds.csv", index=False)
    result["summary"].to_csv(output_dir / "cross_validation_summary.csv", index=False)
    (output_dir / "cross_validation_manifest.json").write_text(
        json.dumps(result["metadata"], indent=2) + "\n"
    )
    return result
