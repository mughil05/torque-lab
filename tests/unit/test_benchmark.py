"""Deterministic, source-independent tests for benchmark statistics/contracts."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from torquelab_ml import benchmark
from torquelab_ml.benchmark import _candidates, _group_bootstrap, _tune, run_benchmark


def test_optional_candidate_registry_is_explicit_and_has_production_baselines():
    candidates, available = _candidates()
    assert "Horsepower baseline" in candidates
    assert "Expanded linear regression" in candidates
    assert "Random forest (production baseline)" in candidates
    assert "Ridge" in candidates and "ElasticNet" in candidates
    assert set(available).issubset({"XGBoost", "LightGBM", "CatBoost"})


def test_group_bootstrap_is_reproducible_and_returns_paired_intervals():
    rows = []
    for group in range(8):
        for model, offset in [("Random forest (production baseline)", 1.0), ("Candidate", .5)]:
            rows.append({"Model": model, "group_key": str(group), "actual_s": 6.0,
                         "predicted_s": 6.0 + offset})
    first, paired = _group_bootstrap(pd.DataFrame(rows), samples=100)
    second, _ = _group_bootstrap(pd.DataFrame(rows), samples=100)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 2
    assert paired.iloc[0]["Mean paired MAE delta (s)"] == pytest.approx(-.5)
    assert paired.iloc[0]["Delta 2.5% (s)"] == pytest.approx(-.5)


def test_benchmark_rejects_invalid_outer_fold_count():
    with pytest.raises(ValueError, match="at least 3"):
        run_benchmark(pd.DataFrame(), outer_splits=2)


def test_inner_group_search_is_deterministic_and_scores_training_only():
    X = pd.DataFrame({"power_hp": range(30)})
    y = pd.Series([float(x) for x in range(30)])
    groups = pd.Series([f"g{x // 3}" for x in range(30)])
    pipeline = benchmark._linear_pipeline(["power_hp"])
    first, first_score = _tune(pipeline, [{"regressor__fit_intercept": [True, False]}], X, y, groups, 71)
    second, second_score = _tune(pipeline, [{"regressor__fit_intercept": [True, False]}], X, y, groups, 71)
    assert first.get_params()["regressor__fit_intercept"] == second.get_params()["regressor__fit_intercept"]
    assert first_score == second_score
    assert first_score < 1e-8


def test_nested_benchmark_stays_inside_training_groups(monkeypatch):
    rng = np.random.default_rng(91)
    rows = []
    for group in range(90):
        for variant in range(2):
            hp = 90 + group * 5 + variant
            weight = 1000 + group * 10
            torque = hp * 1.8
            rows.append({
                "car_id": f"synthetic-{group}-{variant}", "group_key": f"family-{group}",
                "power_hp": hp, "torque_nm": torque, "weight_kg": weight,
                "power_hp_per_1000kg": hp / (weight / 1000),
                "torque_nm_per_1000kg": torque / (weight / 1000),
                "drivetrain": ["FWD", "RWD"][variant],
                "zero_to_sixty_s": float(11 - hp / 100 + rng.normal(0, .1)),
            })
    data = pd.DataFrame(rows)
    def rf_factory():
        return benchmark._pipeline(
            RandomForestRegressor(n_estimators=4, min_samples_leaf=1, random_state=42, n_jobs=1)
        )
    hp_pipeline = benchmark._linear_pipeline(["power_hp"])
    monkeypatch.setattr(benchmark, "_random_forest_pipeline", rf_factory)
    monkeypatch.setattr(benchmark, "_candidates", lambda: ({
        "Random forest (production baseline)": (rf_factory(), [{}]),
        "Horsepower baseline": (hp_pipeline, [{}]),
    }, []))
    monkeypatch.setattr(benchmark, "verify_reproducibility", lambda: {
        "source_revision": "test-revision", "database_sha256": "test-fingerprint"
    })
    monkeypatch.setitem(__import__("sys").modules, "shap", None)
    result = run_benchmark(data, bootstrap_samples=40)
    expected = set(benchmark.original_training_partition(data).car_id)
    assert set(result["predictions"].car_id) == expected
    assert result["manifest"]["final_holdout_used"] is False
    assert result["manifest"]["training_groups"] == 72
    assert result["predictions"].groupby("Model").group_key.nunique().eq(72).all()
    assert result["intervals"].covered.notna().all()
