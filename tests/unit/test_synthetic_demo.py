"""Synthetic demo must be deterministic and independent of source data."""
from __future__ import annotations

import hashlib

import pandas as pd

from torquelab_ml import TARGET
from torquelab_ml.synthetic_demo import build_synthetic_demo, synthetic_demo_data


def test_synthetic_demo_data_is_repeatable_and_grouped() -> None:
    first = synthetic_demo_data()
    second = synthetic_demo_data()

    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 216
    assert first["group_key"].nunique() == 72
    assert first.groupby("group_key")["car_id"].size().eq(3).all()
    assert first["manufacturer"].eq("Synthetic Motors").all()
    assert first["car_id"].str.startswith("SYN-").all()
    assert first[TARGET].between(1.8, 24.0).all()


def test_synthetic_analysis_bundle_has_generated_provenance() -> None:
    bundle = build_synthetic_demo()
    encoded = bundle["data"].to_csv(index=False, lineterminator="\n").encode()

    assert bundle["demo_mode"] is True
    assert bundle["manifest"]["source_repository"] is None
    assert bundle["manifest"]["source_revision"] == "synthetic-generator-v1-seed-2025"
    assert bundle["manifest"]["dataset_sha256"] == hashlib.sha256(encoded).hexdigest()
    assert bundle["split"]["overlapping_groups"] == 0
    assert bundle["models"]["Random forest"] is not None
