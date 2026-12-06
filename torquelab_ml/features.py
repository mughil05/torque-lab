"""Canonical model feature construction for training and prediction inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BOUNDS, LBFT_TO_NM, LB_TO_KG, VALID_DRIVETRAINS


def prediction_frame(power_hp: float, torque_nm: float, weight_kg: float, drivetrain: str) -> pd.DataFrame:
    """Build the same deterministic features used by training for one input."""
    values = [power_hp, torque_nm, weight_kg]
    if not all(np.isfinite(value) for value in values):
        raise ValueError("Horsepower, torque, and weight must be finite numbers")
    if not (50 <= power_hp <= 2500 and 0 < torque_nm <= BOUNDS["torque_lb_ft"][1] * LBFT_TO_NM
            and BOUNDS["curb_weight_lb"][0] * LB_TO_KG <= weight_kg <= BOUNDS["curb_weight_lb"][1] * LB_TO_KG):
        raise ValueError("Input is outside the documented physical feature bounds")
    drive = str(drivetrain).strip().upper()
    if drive not in VALID_DRIVETRAINS:
        raise ValueError(f"Unsupported drivetrain: {drivetrain}")
    tonnes = weight_kg / 1000.0
    return pd.DataFrame([{
        "power_hp": float(power_hp),
        "torque_nm": float(torque_nm),
        "weight_kg": float(weight_kg),
        "power_hp_per_1000kg": float(power_hp / tonnes),
        "torque_nm_per_1000kg": float(torque_nm / tonnes),
        "drivetrain": drive,
    }])
