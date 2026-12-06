"""Group-disjoint split-conformal interval fitting and inference."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import ARTIFACTS, EXPANDED_FEATURES, SEED, TARGET
from .models import _random_forest_pipeline


def conformal_quantile(residuals, coverage: float = 0.90) -> tuple[float, int]:
    """Finite-sample split-conformal order statistic for absolute residuals."""
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between zero and one")
    values = np.asarray(residuals, dtype=float).reshape(-1)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Calibration residuals must be a nonempty finite sample")
    values = np.abs(values)
    rank = int(np.ceil((len(values) + 1) * coverage))
    if rank > len(values):
        return float("inf"), rank
    return float(np.partition(values, rank - 1)[rank - 1]), rank

def prediction_interval(point: float, radius: float) -> tuple[float, float]:
    """Return a physically nonnegative symmetric interval around one prediction."""
    if not np.isfinite(point) or radius < 0 or np.isnan(radius):
        raise ValueError("Prediction and interval radius must be valid")
    return max(0.0, float(point) - float(radius)), float(point) + float(radius)

def predict_with_conformal_interval(
    model: Any, row: pd.DataFrame, residuals: Iterable[float], coverage: float = 0.90
) -> dict[str, float | int]:
    """Predict with the distinct calibration RF and its matching residual quantile."""
    if not set(EXPANDED_FEATURES).issubset(row.columns):
        raise ValueError("Prediction row is missing model features")
    point = float(model.predict(row[EXPANDED_FEATURES])[0])
    if not np.isfinite(point):
        raise ValueError("Calibration model returned a non-finite estimate")
    radius, rank = conformal_quantile(residuals, coverage)
    lower, upper = prediction_interval(point, radius)
    return {"point_s": point, "lower_s": lower, "upper_s": upper,
            "radius_s": radius, "coverage": coverage, "quantile_rank": rank}

def group_conformal_calibration(
    data: pd.DataFrame, coverage: float = 0.90
) -> dict[str, Any]:
    """Fit a separate RF and calibrate it using group-disjoint rows from original training only.

    The final grouped holdout is never used for model fitting or quantile choice.
    After fixing the calibration quantile, it is used once to estimate empirical
    coverage and mean interval width for this separate calibration model.
    """
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between zero and one")
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    training_idx, holdout_idx = next(outer.split(data, data[TARGET], groups=data["group_key"]))
    training = data.iloc[training_idx].copy()
    holdout = data.iloc[holdout_idx].copy()
    inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED + 1)
    fit_idx, calibration_idx = next(
        inner.split(training, training[TARGET], groups=training["group_key"])
    )
    fit = training.iloc[fit_idx].copy()
    calibration = training.iloc[calibration_idx].copy()
    fit_groups, calibration_groups = set(fit["group_key"]), set(calibration["group_key"])
    holdout_groups = set(holdout["group_key"])
    assert fit_groups.isdisjoint(calibration_groups)
    assert fit_groups.isdisjoint(holdout_groups)
    assert calibration_groups.isdisjoint(holdout_groups)

    model = _random_forest_pipeline()
    model.fit(fit[EXPANDED_FEATURES], fit[TARGET])
    calibration_prediction = model.predict(calibration[EXPANDED_FEATURES])
    calibration_residual_rows = calibration[["car_id", "group_key"]].copy()
    calibration_residual_rows["absolute_residual_s"] = np.abs(
        calibration[TARGET].to_numpy() - calibration_prediction
    )
    # One maximum score per held-out nameplate gives group-level calibration,
    # avoiding treating correlated trims as independent calibration examples.
    absolute_residuals = calibration_residual_rows.groupby("group_key")["absolute_residual_s"].max()
    radius, rank = conformal_quantile(absolute_residuals.to_numpy(), coverage)

    # Holdout is touched only after model and interval width are fixed.
    holdout_prediction = model.predict(holdout[EXPANDED_FEATURES])
    bounds = [prediction_interval(value, radius) for value in holdout_prediction]
    intervals = holdout[["car_id", "manufacturer", "model", "year", "drivetrain", TARGET]].copy()
    intervals["calibration_rf_prediction_s"] = holdout_prediction
    intervals["lower_s"] = [pair[0] for pair in bounds]
    intervals["upper_s"] = [pair[1] for pair in bounds]
    covered = intervals[TARGET].between(intervals["lower_s"], intervals["upper_s"], inclusive="both")
    intervals["covered"] = covered
    intervals["_group"] = intervals["car_id"].map(holdout.set_index("car_id")["group_key"])
    holdout_groups_covered = intervals.groupby("_group", observed=True)["covered"].all()

    def group_hash(values):
        return hashlib.sha256("\n".join(sorted(map(str, values))).encode()).hexdigest()

    metadata = {
        "method": "split conformal absolute residuals with GroupShuffleSplit partitions",
        "coverage": coverage,
        "quantile_radius_s": radius,
        "finite_sample_rank_1_based": rank,
        "calibration_residual_count": len(absolute_residuals),
        "calibration_residual_unit": "maximum absolute residual per calibration nameplate group",
        "fit_rows": len(fit), "calibration_rows": len(calibration),
        "fit_groups": len(fit_groups), "calibration_groups": len(calibration_groups),
        "original_training_rows": len(training), "final_holdout_rows": len(holdout),
        "final_holdout_groups": len(holdout_groups),
        "fit_calibration_group_overlap": len(fit_groups & calibration_groups),
        "fit_holdout_group_overlap": len(fit_groups & holdout_groups),
        "calibration_holdout_group_overlap": len(calibration_groups & holdout_groups),
        "holdout_empirical_coverage": float(covered.mean()),
        "holdout_all_vehicles_covered_group_fraction": float(holdout_groups_covered.mean()),
        "holdout_mean_interval_width_s": float((intervals["upper_s"] - intervals["lower_s"]).mean()),
        "holdout_evaluation_rows": len(intervals),
        "fit_ids_sha256": group_hash(fit["car_id"]),
        "calibration_ids_sha256": group_hash(calibration["car_id"]),
        "holdout_ids_sha256": group_hash(holdout["car_id"]),
        "assumptions": "Approximate exchangeability of group-sampled calibration and future examples; within-nameplate dependence can weaken nominal marginal coverage.",
    }
    return {
        "model": model, "metadata": metadata,
        "absolute_residuals": pd.DataFrame({
            "group_key": absolute_residuals.index.astype(str),
            "absolute_residual_s": absolute_residuals.to_numpy(),
        }),
        "holdout_intervals": intervals,
        "partition_ids": {
            "fit": set(fit["car_id"].astype(str)),
            "calibration": set(calibration["car_id"].astype(str)),
            "holdout": set(holdout["car_id"].astype(str)),
            "fit_groups": fit_groups, "calibration_groups": calibration_groups,
            "holdout_groups": holdout_groups,
        },
    }

def save_group_conformal_artifacts(data: pd.DataFrame, output_dir: Path = ARTIFACTS,
                                  coverage: float = 0.90) -> dict[str, Any]:
    """Persist only the independent calibration model and its local diagnostics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    result = group_conformal_calibration(data, coverage)
    joblib.dump(result["model"], output_dir / "calibration_rf.joblib", compress=3)
    result["absolute_residuals"].to_csv(output_dir / "calibration_residuals.csv", index=False)
    result["holdout_intervals"].to_csv(output_dir / "calibrated_holdout_intervals.csv", index=False)
    (output_dir / "calibration_manifest.json").write_text(json.dumps(result["metadata"], indent=2) + "\n")
    return result
