"""Validated prediction, support-range checks, tuning, and observed leaderboards."""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any

from .config import BOUNDS, EXPANDED_FEATURES, LB_TO_KG, NUMERIC_FEATURES, TARGET
from .features import prediction_frame


def predict_vehicle(
    models: dict[str, Any], power_hp: float, torque_nm: float,
    weight_kg: float, drivetrain: str,
) -> dict[str, float]:
    """Return finite, physically bounded predictions from fitted pipelines."""
    row = prediction_frame(power_hp, torque_nm, weight_kg, drivetrain)
    output = {}
    for name, model in models.items():
        features = ["power_hp"] if name == "Horsepower baseline" else EXPANDED_FEATURES
        value = float(model.predict(row[features])[0])
        if not np.isfinite(value) or not BOUNDS["zero_to_sixty_s"][0] <= value <= BOUNDS["zero_to_sixty_s"][1]:
            raise ValueError(f"{name} produced a 0-60 estimate outside 1–30 seconds; input is unsupported")
        output[name] = value
    return output

def input_support(data: pd.DataFrame) -> dict[str, Any]:
    """Summarize marginal and joint support; call with training rows only."""
    support = {
        "numeric": {
            feature: [float(data[feature].quantile(0.05)), float(data[feature].quantile(0.95))]
            for feature in NUMERIC_FEATURES
        },
        "drivetrain": sorted(data["drivetrain"].unique().tolist()),
    }
    values = data[NUMERIC_FEATURES].to_numpy(dtype=float)
    scales = data[NUMERIC_FEATURES].quantile(.75).to_numpy() - data[NUMERIC_FEATURES].quantile(.25).to_numpy()
    fallback = data[NUMERIC_FEATURES].std(ddof=0).to_numpy()
    scales = np.where(np.isfinite(scales) & (scales > 0), scales, fallback)
    scales = np.where(np.isfinite(scales) & (scales > 0), scales, 1.0)
    normalized = values / scales
    distances = np.sqrt(np.square(normalized[:, None, :] - normalized[None, :, :]).sum(axis=2))
    drive = data["drivetrain"].astype(str).str.upper().to_numpy()
    distances += (drive[:, None] != drive[None, :]) * 0.75
    if "group_key" in data:
        same_group = data["group_key"].astype(str).to_numpy()[:, None] == data["group_key"].astype(str).to_numpy()[None, :]
        distances[same_group] = np.inf
    else:
        np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    finite = nearest[np.isfinite(nearest)]
    support["joint"] = {
        "features": list(NUMERIC_FEATURES),
        "scales": {name: float(value) for name, value in zip(NUMERIC_FEATURES, scales)},
        "drivetrain_mismatch_penalty": 0.75,
        "leave_group_out_nearest_distance_95th": float(np.quantile(finite, .95)) if len(finite) else float("inf"),
        "calibration_rows": int(len(finite)),
        "distance_description": "Nearest training record in IQR-scaled expanded numeric space plus drivetrain mismatch penalty; reference distances are leave-nameplate-out training neighbors.",
        "reference_matrix": values.tolist(),
        "reference_drivetrain": drive.tolist(),
    }
    return support


def input_reliability(support: dict[str, Any], inputs: pd.DataFrame) -> dict[str, Any]:
    """Assess marginal and joint support; flags are warnings, not guarantees."""
    row = inputs.iloc[0]
    outside = [
        feature for feature, (low, high) in support.get("numeric", {}).items()
        if row[feature] < low or row[feature] > high
    ]
    if row["drivetrain"] not in set(support.get("drivetrain", [])):
        outside.append("drivetrain")
    joint = support.get("joint")
    distance = None
    limit = None
    if joint:
        scales = np.asarray([joint["scales"][f] for f in joint["features"]], dtype=float)
        query = inputs[joint["features"]].to_numpy(dtype=float)[0]
        # Training support summaries persist the scaled training matrix to local artifacts.
        reference = np.asarray(joint.get("reference_matrix", []), dtype=float)
        if reference.ndim == 2 and len(reference):
            normalized = (reference - query) / scales
            mismatch = np.asarray(joint.get("reference_drivetrain", []), dtype=str) != str(row["drivetrain"]).upper()
            distances = np.sqrt(np.square(normalized).sum(axis=1) + np.square(.75 * mismatch))
            distance = float(np.min(distances))
            limit = float(joint["leave_group_out_nearest_distance_95th"])
            if distance > limit:
                outside.append("joint specification pattern")
    severe = bool(distance is not None and limit is not None and distance > 1.5 * limit)
    return {
        "is_out_of_distribution": bool(outside),
        "severity": "high" if severe else ("caution" if outside else "within observed support"),
        "outside_features": outside,
        "nearest_joint_distance": distance,
        "joint_distance_limit": limit,
        "message": "Input is outside observed training support; prediction reliability is reduced." if outside else "Input falls within the measured training support; this is not a guarantee of accuracy.",
    }

def out_of_distribution_features(
    support: dict[str, Any], inputs: pd.DataFrame
) -> list[str]:
    """Name inputs outside the training-only central 90% support bounds."""
    return list(input_reliability(support, inputs)["outside_features"])

def tune_vehicle(
    models: dict[str, Any], support: dict[str, Any], vehicle: pd.Series | dict[str, Any],
    power_hp: float, weight_lb: float, torque_nm: float | None = None,
) -> dict[str, Any]:
    """Compare a saved Random Forest prediction for a real row and a hypothetical edit."""
    original = dict(vehicle)
    original_row = prediction_frame(
        float(original["power_hp"]), float(original["torque_nm"]),
        float(original["weight_kg"]), str(original["drivetrain"]),
    )
    modified_weight_kg = float(weight_lb) * LB_TO_KG
    modified_torque_nm = float(original["torque_nm"] if torque_nm is None else torque_nm)
    modified_row = prediction_frame(
        float(power_hp), modified_torque_nm, modified_weight_kg,
        str(original["drivetrain"]),
    )
    model = models["Random forest"]
    original_prediction = float(model.predict(original_row[EXPANDED_FEATURES])[0])
    modified_prediction = float(model.predict(modified_row[EXPANDED_FEATURES])[0])
    if not all(np.isfinite(value) for value in (original_prediction, modified_prediction)):
        raise ValueError("Random Forest returned a non-finite estimate")
    reliability = input_reliability(support, modified_row)
    return {
        "original_row": original_row,
        "modified_row": modified_row,
        "original_prediction_s": original_prediction,
        "modified_prediction_s": modified_prediction,
        "change_s": modified_prediction - original_prediction,
        "original_power_hp_per_1000kg": float(original_row.iloc[0]["power_hp_per_1000kg"]),
        "modified_power_hp_per_1000kg": float(modified_row.iloc[0]["power_hp_per_1000kg"]),
        "modified_torque_nm": modified_torque_nm,
        "outside_features": reliability["outside_features"],
        "reliability": reliability,
    }

def leaderboard(data: pd.DataFrame, ranking: str, manufacturer: str = "All manufacturers",
                drivetrain: str = "All drivetrains") -> pd.DataFrame:
    """Return a stable, identity-deduplicated leaderboard from observed rows."""
    frame = data.copy()
    if manufacturer != "All manufacturers":
        frame = frame[frame["manufacturer"] == manufacturer]
    if drivetrain != "All drivetrains":
        frame = frame[frame["drivetrain"] == drivetrain]
    frame["power_to_weight_hp_per_1000kg"] = frame["power_hp"] / (frame["weight_kg"] / 1000.0)
    sort_columns = {
        "Fastest measured 0–60 mph": [TARGET, "manufacturer", "model", "year", "car_id"],
        "Highest horsepower": ["power_hp", "manufacturer", "model", "year", "car_id"],
        "Best horsepower-to-weight": ["power_to_weight_hp_per_1000kg", "manufacturer", "model", "year", "car_id"],
    }
    if ranking not in sort_columns:
        raise ValueError(f"Unsupported leaderboard ranking: {ranking}")
    ascending = [ranking == "Fastest measured 0–60 mph"] + [True] * 4
    frame = frame.sort_values(sort_columns[ranking], ascending=ascending, kind="mergesort")
    frame = frame.drop_duplicates(subset=["manufacturer", "model", "year"], keep="first")
    return frame
