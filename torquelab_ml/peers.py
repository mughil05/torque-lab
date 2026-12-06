"""Deterministic nearest-vehicle and observed-peer performance analytics."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .config import TARGET

PEER_FEATURES = ("power_hp", "torque_nm", "weight_kg")


def _robust_scales(data: pd.DataFrame) -> np.ndarray:
    values = data.loc[:, PEER_FEATURES].astype(float)
    scales = (values.quantile(.75) - values.quantile(.25)).to_numpy(dtype=float)
    fallback = values.std(ddof=0).to_numpy(dtype=float)
    scales = np.where(np.isfinite(scales) & (scales > 0), scales, fallback)
    return np.where(np.isfinite(scales) & (scales > 0), scales, 1.0)


def comparable_vehicles(
    data: pd.DataFrame,
    query: Mapping[str, Any] | pd.Series,
    *,
    limit: int = 5,
    exclude_car_id: str | None = None,
) -> pd.DataFrame:
    """Return nearest rows by IQR-scaled power/torque/weight and drivetrain.

    Distance is Euclidean in robustly scaled specifications, plus a fixed 0.75
    penalty for a drivetrain mismatch. Ties resolve by stable identity fields.
    This is a descriptive similarity score, not a claim of equivalent vehicles.
    """
    if limit < 1:
        raise ValueError("limit must be positive")
    required = {*PEER_FEATURES, "drivetrain", "car_id", "manufacturer", "model", "year", TARGET}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Peer data is missing columns: {', '.join(sorted(missing))}")
    query_values = np.asarray([float(query[name]) for name in PEER_FEATURES], dtype=float)
    if not np.isfinite(query_values).all():
        raise ValueError("Peer query specifications must be finite")
    scales = _robust_scales(data)
    values = data.loc[:, PEER_FEATURES].to_numpy(dtype=float)
    normalized = (values - query_values) / scales
    drive_mismatch = data["drivetrain"].astype(str).str.upper().to_numpy() != str(query["drivetrain"]).upper()
    distance = np.sqrt(np.square(normalized).sum(axis=1) + np.square(.75 * drive_mismatch))
    frame = data.copy()
    frame["similarity_distance"] = distance
    if exclude_car_id is not None:
        frame = frame.loc[frame["car_id"].astype(str) != str(exclude_car_id)]
    frame = frame.sort_values(
        ["similarity_distance", "manufacturer", "model", "year", "car_id"],
        kind="mergesort",
    )
    return frame.head(limit).reset_index(drop=True)


def peer_performance_summary(peers: pd.DataFrame, reference_seconds: float) -> dict[str, float | int]:
    """Compare a point estimate with peer *observations*, clearly by role."""
    if peers.empty:
        raise ValueError("At least one comparable vehicle is required")
    if not np.isfinite(reference_seconds) or not 1 <= reference_seconds <= 30:
        raise ValueError("Reference acceleration time must be between 1 and 30 seconds")
    observed = peers[TARGET].astype(float).to_numpy()
    slower = observed > reference_seconds
    equal = np.isclose(observed, reference_seconds)
    return {
        "peer_count": int(len(peers)),
        "observed_peer_median_s": float(np.median(observed)),
        "faster_than_peer_fraction": float((slower.sum() + .5 * equal.sum()) / len(peers)),
        "fastest_peer_observed_s": float(observed.min()),
        "slowest_peer_observed_s": float(observed.max()),
    }
