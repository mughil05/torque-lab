"""Fit production estimators and compute fixed-holdout model diagnostics."""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit

from .config import EXPANDED_FEATURES, SEED, TARGET
from .evaluation import _metrics
from .inference import input_support
from .models import _linear_pipeline, _random_forest_pipeline


def original_training_partition(data: pd.DataFrame) -> pd.DataFrame:
    """Return only the training rows from the immutable seed-42 grouped split."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, _ = next(splitter.split(data, data[TARGET], groups=data["group_key"]))
    return data.iloc[train_idx].copy()

def evaluate_models(data: pd.DataFrame) -> dict[str, Any]:
    """Train the requested three models and diagnostics on one grouped holdout."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_index, test_index = next(splitter.split(data, data[TARGET], groups=data["group_key"]))
    train = data.iloc[train_index].copy()
    test = data.iloc[test_index].copy()
    assert set(train["group_key"]).isdisjoint(set(test["group_key"]))
    y_train, y_test = train[TARGET], test[TARGET]

    specs = [
        ("Horsepower baseline", ["power_hp"], _linear_pipeline(["power_hp"])),
        ("Expanded linear regression", EXPANDED_FEATURES, _linear_pipeline(EXPANDED_FEATURES)),
        ("Random forest", EXPANDED_FEATURES, _random_forest_pipeline()),
    ]
    fitted = {}
    metric_rows = []
    prediction_frame = test[["car_id", "manufacturer", "model", "trim", "year", "drivetrain", TARGET, "group_key"]].copy()
    for name, features, pipeline in specs:
        pipeline.fit(train[features], y_train)
        pred = pipeline.predict(test[features])
        fitted[name] = (pipeline, features)
        prediction_frame[name] = pred
        metric_rows.append({"Model": name, **_metrics(y_test, pred)})
    metrics = pd.DataFrame(metric_rows)

    # Test whether each feature family contributes to the full linear model.
    # Ratios are removed with the source dimensions on which they depend.
    ablation_groups = {
        "Horsepower": {"power_hp", "power_hp_per_1000kg"},
        "Torque": {"torque_nm", "torque_nm_per_1000kg"},
        "Weight": {"weight_kg", "power_hp_per_1000kg", "torque_nm_per_1000kg"},
        "Drivetrain": {"drivetrain"},
    }
    full_features = EXPANDED_FEATURES
    full_pred = prediction_frame["Expanded linear regression"].to_numpy()
    full_metrics = _metrics(y_test, full_pred)
    ablation_rows = []
    for group_name, excluded in ablation_groups.items():
        retained = [f for f in full_features if f not in excluded]
        reduced = _linear_pipeline(retained)
        reduced.fit(train[retained], y_train)
        reduced_metrics = _metrics(y_test, reduced.predict(test[retained]))
        ablation_rows.append({
            "Removed feature family": group_name,
            "MAE without family (s)": reduced_metrics["MAE (s)"],
            "MAE increase vs full (s)": reduced_metrics["MAE (s)"] - full_metrics["MAE (s)"],
            "R² without family": reduced_metrics["R²"],
            "R² change vs full": full_metrics["R²"] - reduced_metrics["R²"],
        })
    ablation = pd.DataFrame(ablation_rows)

    forest = fitted["Random forest"][0]
    importance = permutation_importance(
        forest, test[EXPANDED_FEATURES], y_test,
        scoring="neg_mean_absolute_error", n_repeats=12, random_state=SEED, n_jobs=1,
    )
    importance_frame = pd.DataFrame({
        "Feature": EXPANDED_FEATURES,
        "MAE increase when shuffled (s)": importance.importances_mean,
        "Standard deviation (s)": importance.importances_std,
    }).sort_values("MAE increase when shuffled (s)", ascending=False)

    split_info = {
        "random_seed": SEED,
        "splitter": "GroupShuffleSplit",
        "test_size_target": 0.20,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_groups": int(train["group_key"].nunique()),
        "test_groups": int(test["group_key"].nunique()),
        "overlapping_groups": len(set(train["group_key"]) & set(test["group_key"])),
        "target_test_mean_s": float(y_test.mean()),
        "target_test_sd_s": float(y_test.std(ddof=1)),
    }
    return {
        "metrics": metrics,
        "ablation": ablation,
        "importance": importance_frame,
        "predictions": prediction_frame,
        "models": {name: item[0] for name, item in fitted.items()},
        "split": split_info,
        "input_support": input_support(train),
    }
