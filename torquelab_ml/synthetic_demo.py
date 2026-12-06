"""Build a deterministic, explicitly fictional dataset for portfolio demos."""
from __future__ import annotations

import hashlib
import platform
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from .calibration import group_conformal_calibration
from .config import EXPANDED_FEATURES, SEED, TARGET
from .evaluation import grouped_cross_validation
from .features import prediction_frame
from .inference import input_support
from .training import evaluate_models, original_training_partition


def synthetic_demo_data(*, seed: int = 2025, groups: int = 72, variants: int = 3) -> pd.DataFrame:
    """Return synthetic vehicle-like rows; none are sourced or observed vehicles."""
    if groups < 20 or variants < 2:
        raise ValueError("Synthetic demo needs at least 20 groups and two variants per group")
    rng = np.random.default_rng(seed)
    drivetrains = np.asarray(["FWD", "RWD", "AWD", "4WD"])
    bodies = np.asarray(["Coupe", "Sedan", "SUV", "Wagon"])
    rows: list[dict[str, Any]] = []
    for family in range(groups):
        family_power = float(rng.integers(100, 650))
        family_weight = float(rng.integers(1150, 2550))
        drivetrain = str(drivetrains[family % len(drivetrains)])
        body = str(bodies[(family // 2) % len(bodies)])
        for variant in range(variants):
            power = float(np.clip(family_power + rng.normal(0, 24), 65, 850))
            weight = float(np.clip(family_weight + rng.normal(0, 55), 950, 3000))
            torque = float(np.clip(power * rng.uniform(1.05, 1.65), 100, 1300))
            row = prediction_frame(power, torque, weight, drivetrain).iloc[0].to_dict()
            # This deterministic formula is for UI and pipeline demonstrations only.
            # Its residual is generated noise, not an observed test result.
            target = np.clip(
                11.8 - .013 * power + .00135 * weight
                - .0007 * torque + (0.3 if drivetrain == "FWD" else 0)
                + rng.normal(0, .32),
                1.8, 24.0,
            )
            rows.append({
                **row,
                "car_id": f"SYN-{family:03d}-{variant:02d}",
                "manufacturer": "Synthetic Motors",
                "model": f"Prototype {family + 1:03d}",
                "trim": f"Variant {variant + 1}",
                "year": 2020 + family % 7,
                "group_key": f"synthetic::prototype-{family:03d}",
                "body_style": body,
                "propulsion": "Synthetic gasoline-like example",
                TARGET: float(target),
            })
    return pd.DataFrame(rows).sort_values(["group_key", "car_id"], kind="mergesort").reset_index(drop=True)


def build_synthetic_demo() -> dict[str, Any]:
    """Build an in-memory app bundle without source data or artifact writes."""
    data = synthetic_demo_data()
    result = evaluate_models(data)
    cv_folds, cv_result = grouped_cross_validation(data)
    calibration = group_conformal_calibration(data, coverage=.90)
    predictions = result["predictions"].merge(
        data[["car_id", "power_hp", "weight_kg"]],
        on="car_id", how="left", validate="one_to_one",
    )
    training = original_training_partition(data)
    background = training.sort_values("car_id", kind="mergesort").sample(
        n=min(60, len(training)), random_state=SEED
    )[[*EXPANDED_FEATURES]].reset_index(drop=True)
    fingerprint = hashlib.sha256(
        data.to_csv(index=False, lineterminator="\n").encode("utf-8")
    ).hexdigest()
    preparation = {
        "synthetic_demo": True,
        "clean_rows": int(len(data)),
        "total_source_rows": int(len(data)),
        "exact_source_gasoline_pool": 0,
        "unique_nameplate_groups": int(data.group_key.nunique()),
    }
    manifest = {
        "runtime": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "source_repository": None,
        "source_revision": "synthetic-generator-v1-seed-2025",
        "dataset_sha256": fingerprint,
        "dataset_kind": "deterministic synthetic demo; generated target formula, not observed vehicle data",
        "preparation": preparation,
        "split": result["split"],
        "models": result["metrics"].to_dict(orient="records"),
        "redistribution": "Generated synthetic examples only; no source-derived data or trained artifact is written.",
    }
    return {
        **result,
        "data": data,
        "predictions": predictions,
        "cv_folds": cv_folds,
        "cv_summary": cv_result["summary"],
        "cv_manifest": cv_result["metadata"],
        "input_support": input_support(training),
        "calibration_model": calibration["model"],
        "calibration_residuals": calibration["absolute_residuals"]["absolute_residual_s"].to_numpy(),
        "calibration_manifest": calibration["metadata"],
        "manifest": manifest,
        "exclusions": preparation,
        "shap_background": background,
        "shap_model_key": "synthetic-demo-seed-2025",
        "shap_background_key": fingerprint,
        "demo_mode": True,
    }
