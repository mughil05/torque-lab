"""Training-only grouped model benchmarking and statistical comparisons.

The inspected legacy holdout is deliberately excluded. Optional boosting libraries
are used only when installed in the current environment.
"""
from __future__ import annotations

import importlib.util
from importlib.metadata import PackageNotFoundError, version
import json
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterSampler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ARTIFACTS, EXPANDED_FEATURES, NUMERIC_FEATURES, SEED, TARGET
from .models import _linear_pipeline, _random_forest_pipeline
from .training import original_training_partition
from verify_reproducibility import verify_reproducibility

OPTIONAL_PACKAGES = {"XGBoost": "xgboost", "LightGBM": "lightgbm", "CatBoost": "catboost"}


def _pipeline(estimator: Any, features: list[str] = EXPANDED_FEATURES, *, scale: bool = False) -> Pipeline:
    numeric = [f for f in features if f != "drivetrain"]
    categorical = [f for f in features if f == "drivetrain"]
    transformers = []
    if numeric:
        transformers.append(("numeric", StandardScaler() if scale else "passthrough", numeric))
    if categorical:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), categorical))
    return Pipeline([("preprocess", ColumnTransformer(transformers)), ("regressor", estimator)])


def _candidates() -> tuple[dict[str, tuple[Pipeline, list[dict[str, Any]]]], list[str]]:
    from sklearn.ensemble import HistGradientBoostingRegressor

    candidates: dict[str, tuple[Pipeline, list[dict[str, Any]]]] = {
        "Horsepower baseline": (_linear_pipeline(["power_hp"]), [{}]),
        "Expanded linear regression": (_linear_pipeline(EXPANDED_FEATURES), [{}]),
        "Random forest (production baseline)": (_random_forest_pipeline(), [{}]),
        "Ridge": (_pipeline(Ridge(), scale=True), [{"regressor__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]}]),
        "ElasticNet": (_pipeline(ElasticNet(max_iter=10000, random_state=SEED), scale=True), [
            {"regressor__alpha": [0.001, 0.01, 0.1], "regressor__l1_ratio": [0.15, 0.5, 0.85]},
        ]),
        "HistGradientBoosting": (_pipeline(HistGradientBoostingRegressor(random_state=SEED)), [
            {"regressor__learning_rate": [0.04, 0.08], "regressor__max_iter": [100, 180],
             "regressor__max_leaf_nodes": [15, 31], "regressor__l2_regularization": [0.0, 1.0]},
        ]),
    }
    available = []
    for name, package in OPTIONAL_PACKAGES.items():
        if importlib.util.find_spec(package) is None:
            continue
        available.append(name)
        if name == "XGBoost":
            from xgboost import XGBRegressor
            candidates[name] = (_pipeline(XGBRegressor(objective="reg:squarederror", n_estimators=150,
                random_state=SEED, n_jobs=1, verbosity=0)), [
                {"regressor__max_depth": [2, 4], "regressor__learning_rate": [0.03, 0.08],
                 "regressor__subsample": [0.8, 1.0], "regressor__colsample_bytree": [0.8, 1.0]},
            ])
        elif name == "LightGBM":
            from lightgbm import LGBMRegressor
            candidates[name] = (_pipeline(LGBMRegressor(n_estimators=150, random_state=SEED,
                n_jobs=1, verbosity=-1)), [
                {"regressor__num_leaves": [7, 15, 31], "regressor__learning_rate": [0.03, 0.08],
                 "regressor__min_child_samples": [10, 20]},
            ])
        else:
            from catboost import CatBoostRegressor
            candidates[name] = (_pipeline(CatBoostRegressor(iterations=150, verbose=False,
                random_seed=SEED, thread_count=1, allow_writing_files=False)), [
                {"regressor__depth": [4, 6], "regressor__learning_rate": [0.03, 0.08],
                 "regressor__l2_leaf_reg": [3, 8]},
            ])
    return candidates, available


def _tune(base: Pipeline, spaces: list[dict[str, Any]], X: pd.DataFrame, y: pd.Series,
          groups: pd.Series, seed: int) -> tuple[Pipeline, float]:
    """Select at most three sampled settings using grouped inner folds."""
    if len(spaces) == 1 and spaces[0] == [{}]:
        return clone(base), 0.0
    samples: list[dict[str, Any]] = []
    for space in spaces:
        samples.extend(list(ParameterSampler(space, n_iter=min(3, int(np.prod([len(v) for v in space.values()]))), random_state=seed)))
    samples = samples[:3]
    splitter = GroupKFold(n_splits=3)
    best_score, best = float("inf"), samples[0]
    for params in samples:
        fold_scores = []
        for fit_idx, val_idx in splitter.split(X, y, groups):
            model = clone(base).set_params(**params)
            model.fit(X.iloc[fit_idx], y.iloc[fit_idx])
            fold_scores.append(float(np.mean(np.abs(y.iloc[val_idx].to_numpy() - model.predict(X.iloc[val_idx])))))
        score = float(np.mean(fold_scores))
        if score < best_score:
            best_score, best = score, params
    return clone(base).set_params(**best), best_score


def _group_bootstrap(predictions: pd.DataFrame, samples: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    summary, pairs = [], []
    # Resample the shared group list, preserving paired predictions across models.
    groups = sorted(predictions["group_key"].unique())
    group_rows = {g: predictions.index[predictions.group_key.eq(g)].to_numpy() for g in groups}
    names = list(predictions.Model.unique())
    boot: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(samples):
        sampled = rng.choice(groups, size=len(groups), replace=True)
        indices = np.concatenate([group_rows[g] for g in sampled])
        sample = predictions.loc[indices]
        for name in names:
            rows = sample[sample.Model.eq(name)]
            boot[name].append(float(np.mean(np.abs(rows.actual_s - rows.predicted_s))))
    for name, values in boot.items():
        summary.append({"Model": name, "MAE group-bootstrap 2.5% (s)": np.quantile(values, .025),
                        "MAE group-bootstrap 97.5% (s)": np.quantile(values, .975)})
    champion = "Random forest (production baseline)"
    if champion in boot:
        for name, values in boot.items():
            if name == champion:
                continue
            diff = np.asarray(values) - np.asarray(boot[champion])
            pairs.append({"Model versus RF": name, "Mean paired MAE delta (s)": float(diff.mean()),
                          "Delta 2.5% (s)": float(np.quantile(diff, .025)),
                          "Delta 97.5% (s)": float(np.quantile(diff, .975)),
                          "Bootstrap two-sided p": float(min(1.0, 2 * (min((diff <= 0).sum(), (diff >= 0).sum()) + 1) / (len(diff) + 1)))})
    return pd.DataFrame(summary), pd.DataFrame(pairs)


def run_benchmark(data: pd.DataFrame, *, outer_splits: int = 3, bootstrap_samples: int = 1000) -> dict[str, Any]:
    """Run nested grouped CV only within the original training groups."""
    started = time.perf_counter()
    if outer_splits < 3:
        raise ValueError("outer_splits must be at least 3")
    provenance = verify_reproducibility()
    training = original_training_partition(data).reset_index(drop=True)
    candidates, optional_available = _candidates()
    splitter = GroupKFold(n_splits=outer_splits)
    prediction_rows, fold_rows, fit_times, latency_rows, tuning_rows = [], [], {}, {}, []
    residual_rows = []
    interval_rows = []
    feature_sets = {
        "full": EXPANDED_FEATURES,
        "without power-to-weight": [f for f in EXPANDED_FEATURES if f != "power_hp_per_1000kg"],
        "without torque-to-weight": [f for f in EXPANDED_FEATURES if f != "torque_nm_per_1000kg"],
        "without both ratios": [f for f in EXPANDED_FEATURES if f not in {"power_hp_per_1000kg", "torque_nm_per_1000kg"}],
    }
    # Nested grouped selection: each outer validation group is excluded from all tuning.
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(training, training[TARGET], training.group_key), 1):
        train, valid = training.iloc[train_idx], training.iloc[valid_idx]
        assert set(train.group_key).isdisjoint(set(valid.group_key))
        X_train, y_train = train[EXPANDED_FEATURES], train[TARGET]
        for name, (base, spaces) in candidates.items():
            start = time.perf_counter()
            model, inner_mae = _tune(base, spaces, X_train, y_train, train.group_key, SEED + fold)
            model.fit(X_train, y_train)
            fitted_seconds = time.perf_counter() - start
            validation_features = valid[EXPANDED_FEATURES]
            model.predict(validation_features)  # warm the estimator once
            start_infer = time.perf_counter()
            for _ in range(10):
                pred = model.predict(validation_features)
            infer_seconds = (time.perf_counter() - start_infer) / (10 * max(1, len(valid)))
            fit_times.setdefault(name, []).append(fitted_seconds)
            latency_rows.setdefault(name, []).append(infer_seconds)
            residual = pred - valid[TARGET].to_numpy()
            support_low = train[NUMERIC_FEATURES].min()
            support_high = train[NUMERIC_FEATURES].max()
            outside = ((valid[NUMERIC_FEATURES] < support_low) | (valid[NUMERIC_FEATURES] > support_high)).any(axis=1).to_numpy()
            fold_rows.append({"Fold": fold, "Model": name, "MAE (s)": float(np.mean(np.abs(residual))),
                              "RMSE (s)": float(np.sqrt(np.mean(residual ** 2))),
                              "R²": float(1 - np.sum(residual ** 2) / np.sum((valid[TARGET] - valid[TARGET].mean()) ** 2)),
                              "Train seconds including tuning": fitted_seconds,
                              "Inference microseconds per row": infer_seconds * 1e6,
                              "Inner grouped-CV MAE (s)": inner_mae})
            tuning_rows.append({"Fold": fold, "Model": name, "Inner CV MAE (s)": inner_mae})
            for row_index, truth, estimate in zip(valid.index, valid[TARGET], pred):
                source = valid.loc[row_index]
                prediction_rows.append({"Fold": fold, "Model": name, "car_id": source.car_id,
                    "group_key": source.group_key, "actual_s": float(truth), "predicted_s": float(estimate),
                    "power_hp": float(source.power_hp), "weight_kg": float(source.weight_kg),
                    "drivetrain": source.drivetrain, "outside_numeric_training_range": bool(outside[list(valid.index).index(row_index)])})
        # Same outer fold ablation; RF hyperparameters remain the established production values.
        for ablation, features in feature_sets.items():
            model = _random_forest_pipeline() if ablation == "full" else _pipeline(
                RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=1.0,
                                      random_state=SEED, n_jobs=1), features)
            model.fit(train[features], train[TARGET])
            pred = model.predict(valid[features])
            residual = pred - valid[TARGET].to_numpy()
            residual_rows.extend({"Fold": fold, "Feature set": ablation, "group_key": g,
                                 "actual_s": float(y), "predicted_s": float(p)}
                                for g, y, p in zip(valid.group_key, valid[TARGET], pred))
        # Group-disjoint fit/calibration partitions, both inside the outer training fold.
        # The outer validation fold is only used after the radius has been fixed.
        inner_split = GroupShuffleSplit(n_splits=1, test_size=.20, random_state=SEED + 100 + fold)
        fit_idx, calibration_idx = next(inner_split.split(train, train[TARGET], groups=train.group_key))
        fit, calibration = train.iloc[fit_idx], train.iloc[calibration_idx]
        assert set(fit.group_key).isdisjoint(calibration.group_key)
        calibration_model = _random_forest_pipeline()
        calibration_model.fit(fit[EXPANDED_FEATURES], fit[TARGET])
        cal_residuals = np.abs(calibration[TARGET].to_numpy() - calibration_model.predict(calibration[EXPANDED_FEATURES]))
        calibration_frame = pd.DataFrame({"group_key": calibration.group_key.to_numpy(),
                                           "car_id": calibration.car_id.to_numpy(), "score": cal_residuals})
        group_max_scores = calibration_frame.groupby("group_key").score.max().to_numpy()
        group_rng = np.random.default_rng(SEED + 400 + fold)
        representative_rows = []
        for group_key in sorted(calibration_frame.group_key.unique()):
            group_positions = np.flatnonzero(calibration_frame.group_key.to_numpy() == group_key)
            representative_rows.append(int(group_rng.choice(group_positions)))
        group_sampled_scores = cal_residuals[representative_rows]

        def conformal_radius(scores: np.ndarray) -> float:
            order = int(np.ceil((len(scores) + 1) * .90))
            return float("inf") if order > len(scores) else float(np.partition(scores, order - 1)[order - 1])

        # Maximum residuals support a whole-nameplate-group guarantee. A seeded
        # single row per group instead estimates marginal coverage for a vehicle
        # from a new nameplate; it does not guarantee every vehicle in that group.
        radii = {
            "Group maximum · family coverage": conformal_radius(group_max_scores),
            "One sampled vehicle per group · marginal": conformal_radius(group_sampled_scores),
        }
        interval_prediction = calibration_model.predict(valid[EXPANDED_FEATURES])
        selected_validation = set()
        validation_rng = np.random.default_rng(SEED + 500 + fold)
        for group_key in sorted(valid.group_key.unique()):
            positions = np.flatnonzero(valid.group_key.to_numpy() == group_key)
            selected_validation.add(str(valid.iloc[int(validation_rng.choice(positions))].car_id))
        for method, radius in radii.items():
            for car_id, group, actual, estimate in zip(valid.car_id, valid.group_key, valid[TARGET], interval_prediction):
                low, high = max(0.0, estimate - radius), estimate + radius
                interval_rows.append({"Fold": fold, "Method": method, "car_id": car_id,
                    "group_key": group, "actual_s": float(actual),
                    "lower_s": float(low), "upper_s": float(high), "covered": bool(low <= actual <= high),
                    "selected_group_vehicle": str(car_id) in selected_validation,
                    "width_s": float(high - low)})

    # Descriptive, outer-fold residuals for model and vehicle strata.
    predictions = pd.DataFrame(prediction_rows)
    try:
        from .config import DATABASE
        import sqlite3
        with sqlite3.connect(f"file:{DATABASE}?mode=ro", uri=True) as db:
            body = pd.read_sql_query("SELECT car_id, body_style FROM cars", db)
        predictions = predictions.merge(body, on="car_id", how="left", validate="many_to_one")
    except Exception:
        predictions["body_style"] = "Unavailable"
    predictions["abs_error_s"] = (predictions.predicted_s - predictions.actual_s).abs()
    predictions["horsepower band"] = pd.cut(predictions.power_hp, [-np.inf, 150, 250, 400, np.inf],
        labels=["≤150 hp", "151–250 hp", "251–400 hp", ">400 hp"])
    predictions["weight band"] = pd.cut(predictions.weight_kg, [-np.inf, 1400, 1800, 2300, np.inf],
        labels=["≤1,400 kg", "1,401–1,800 kg", "1,801–2,300 kg", ">2,300 kg"])
    predictions["acceleration band"] = pd.cut(predictions.actual_s, [-np.inf, 4, 6, 8, np.inf],
        labels=["≤4 s", "4–6 s", "6–8 s", ">8 s"])
    residuals = []
    for field in ["body_style", "drivetrain", "horsepower band", "weight band", "acceleration band"]:
        by = predictions.groupby(["Model", field], observed=True).agg(
            MAE_s=("abs_error_s", "mean"), Rows=("abs_error_s", "size"),
            Groups=("group_key", "nunique")).reset_index()
        by = by.rename(columns={field: "Subgroup", "MAE_s": "MAE (s)"})
        by.insert(1, "Dimension", field)
        by = by[(by.Rows >= 10) & (by.Groups >= 5)]
        residuals.append(by)
    ci, paired = _group_bootstrap(predictions, bootstrap_samples)
    folds = pd.DataFrame(fold_rows)
    summary = folds.groupby("Model", sort=False).agg(
        **{"MAE (s)": ("MAE (s)", "mean"), "MAE fold SD (s)": ("MAE (s)", "std"),
           "RMSE (s)": ("RMSE (s)", "mean"), "RMSE fold SD (s)": ("RMSE (s)", "std"),
           "R²": ("R²", "mean"), "R² fold SD": ("R²", "std"),
           "Training seconds (mean)": ("Train seconds including tuning", "mean"),
           "Inference μs / row": ("Inference microseconds per row", "mean")}).reset_index()
    summary = summary.merge(ci, on="Model", how="left")
    ablation = pd.DataFrame(residual_rows)
    ablation_summary = ablation.groupby("Feature set").apply(
        lambda g: pd.Series({"OOF MAE (s)": np.mean(np.abs(g.predicted_s - g.actual_s)),
                             "Rows": len(g), "Groups": g.group_key.nunique()}), include_groups=False).reset_index()
    intervals = pd.DataFrame(interval_rows)
    interval_source = data[["car_id", "drivetrain", "power_hp", "weight_kg"]].copy()
    intervals = intervals.merge(interval_source, on="car_id", how="left", validate="many_to_one")
    try:
        import sqlite3
        from .config import DATABASE
        with sqlite3.connect(f"file:{DATABASE}?mode=ro", uri=True) as db:
            body = pd.read_sql_query("SELECT car_id, body_style FROM cars", db)
        intervals = intervals.merge(body, on="car_id", how="left", validate="many_to_one")
    except Exception:
        intervals["body_style"] = "Unavailable"
    intervals["horsepower band"] = pd.cut(intervals.power_hp, [-np.inf, 150, 250, 400, np.inf],
        labels=["≤150 hp", "151–250 hp", "251–400 hp", ">400 hp"])
    intervals["weight band"] = pd.cut(intervals.weight_kg, [-np.inf, 1400, 1800, 2300, np.inf],
        labels=["≤1,400 kg", "1,401–1,800 kg", "1,801–2,300 kg", ">2,300 kg"])
    intervals["acceleration band"] = pd.cut(intervals.actual_s, [-np.inf, 4, 6, 8, np.inf],
        labels=["≤4 s", "4–6 s", "6–8 s", ">8 s"])
    interval_subgroups = []
    for dimension in ["body_style", "drivetrain", "horsepower band", "weight band", "acceleration band"]:
        table = intervals.groupby(["Method", dimension], observed=True).agg(
            Rows=("covered", "size"), Coverage=("covered", "mean"),
            Mean_width_s=("width_s", "mean"), Groups=("group_key", "nunique")).reset_index()
        table = table[(table.Rows >= 10) & (table.Groups >= 5)].copy()
        table.insert(1, "Dimension", dimension)
        interval_subgroups.append(table.rename(columns={dimension: "Subgroup"}))
    interval_subgroups_df = pd.concat(interval_subgroups, ignore_index=True)
    interval_methods = []
    for method, method_rows in intervals.groupby("Method", sort=False):
        interval_methods.append({"Method": method, "Nominal coverage": .90,
            "All-row coverage": float(method_rows.covered.mean()),
            "One seeded vehicle per validation group coverage": float(method_rows.loc[method_rows.selected_group_vehicle, "covered"].mean()),
            "All vehicles covered within group": float(method_rows.groupby("group_key").covered.all().mean()),
            "Mean interval width (s)": float(method_rows.width_s.mean()),
            "Nameplate groups": int(method_rows.group_key.nunique())})
    interval_methods_df = pd.DataFrame(interval_methods)
    family_result = interval_methods_df.iloc[0]
    interval_summary = {"nominal_coverage": .90,
        "empirical_row_coverage": float(family_result["All-row coverage"]),
        "mean_interval_width_s": float(family_result["Mean interval width (s)"]),
        "group_all_covered_fraction": float(family_result["All vehicles covered within group"]),
        "calibration": "Primary fold-specific RF uses maximum absolute residual per calibration nameplate group; fit and calibration groups are disjoint from each other and outer validation groups."}
    ood_summary = predictions.groupby(["Model", "outside_numeric_training_range"], observed=True).agg(
        Rows=("car_id", "size"), MAE_s=("abs_error_s", "mean")).reset_index()
    # SHAP is explanatory only: select leading model from grouped OOF MAE and
    # compare it with the established RF. Fit only on the original training partition.
    shap_rows: list[dict[str, Any]] = []
    shap_status = "not run"
    try:
        import shap
        leaders = list(summary.sort_values("MAE (s)")["Model"].head(2))
        leaders.append("Random forest (production baseline)")
        for name in dict.fromkeys(leaders):
            base, spaces = candidates[name]
            model, _ = _tune(base, spaces, training[EXPANDED_FEATURES], training[TARGET],
                             training.group_key, SEED + 999)
            model.fit(training[EXPANDED_FEATURES], training[TARGET])
            transformed = model.named_steps["preprocess"].transform(training[EXPANDED_FEATURES])
            background = transformed[:min(40, len(training))]
            sample = transformed[:min(60, len(training))]
            names = model.named_steps["preprocess"].get_feature_names_out()
            explanation_method = "Tree SHAP"
            try:
                explainer = shap.TreeExplainer(model.named_steps["regressor"])
                values = np.asarray(explainer.shap_values(sample))
            except (ValueError, TypeError, AttributeError):
                explanation_method = "Permutation SHAP"
                explainer = shap.Explainer(model.named_steps["regressor"].predict, background,
                                           algorithm="permutation", feature_names=list(names))
                values = np.asarray(explainer(sample, max_evals=2 * len(names) + 1).values)
            shap_rows.extend({"Model": name, "Method": explanation_method, "Feature": str(feature),
                              "Mean absolute SHAP": float(np.mean(np.abs(values[:, i])))}
                             for i, feature in enumerate(names))
        shap_status = "SHAP calculated on up to 60 rows from the original training partition for the two leading OOF models plus production RF (duplicates removed); predictive explanation, not causal effect."
    except Exception as exc:
        shap_status = f"Unavailable for selected local estimators: {type(exc).__name__}: {exc}"
    manifest = {"evaluation": "3-fold nested GroupKFold on original grouped training partition only",
        "final_holdout_used": False, "legacy_holdout_note": "Previously inspected; not treated as untouched or used here.",
        "training_rows": len(training), "training_groups": int(training.group_key.nunique()),
        "outer_folds": outer_splits, "inner_folds": 3, "seed": SEED,
        "tuning": "At most three parameter settings per candidate, three inner grouped folds, MAE objective; n_jobs=1.",
        "optional_boosters_available": optional_available,
        "optional_boosters_skipped": [n for n in OPTIONAL_PACKAGES if n not in optional_available],
        "source_revision": provenance["source_revision"],
        "dataset_sha256": provenance["database_sha256"],
        "runtime_platform": platform.platform(),
        "python_version": platform.python_version(),
        "benchmark_package_versions": {
            package: (version(package) if _has_package(package) else None)
            for package in ["numpy", "pandas", "scikit-learn", "shap", "xgboost", "lightgbm", "catboost"]
        },
        "benchmark_wall_seconds": time.perf_counter() - started,
        "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024),
        "inference_latency_method": "Warm batch prediction repeated ten times per outer fold; reported as mean wall time divided by the number of rows in the validation batch (amortized batch latency, not single-request service latency).",
        "interpretation": "Metrics are grouped out-of-fold estimates on the non-holdout training partition; relationships are predictive, not causal.",
        "shap_status": shap_status}
    return {"summary": summary, "folds": folds, "predictions": predictions,
            "paired_comparisons": paired, "residual_subgroups": pd.concat(residuals, ignore_index=True),
            "ablation": ablation_summary, "intervals": intervals,
            "interval_summary": interval_summary, "interval_methods": interval_methods_df,
            "interval_subgroups": interval_subgroups_df,
            "ood_summary": ood_summary,
            "shap_importance": pd.DataFrame(shap_rows), "manifest": manifest}


def _has_package(package: str) -> bool:
    try:
        version(package)
        return True
    except PackageNotFoundError:
        return False


def save_benchmark(data: pd.DataFrame, output_dir: Path = ARTIFACTS) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_benchmark(data)
    for key in ["summary", "folds", "paired_comparisons", "residual_subgroups", "ablation", "intervals", "interval_methods", "interval_subgroups", "ood_summary", "shap_importance"]:
        result[key].to_csv(output_dir / f"benchmark_{key}.csv", index=False)
    result["manifest"]["interval_summary"] = result["interval_summary"]
    (output_dir / "benchmark_manifest.json").write_text(json.dumps(result["manifest"], indent=2) + "\n")
    return result


def main() -> int:
    from .source import prepare_dataset
    data, _ = prepare_dataset()
    result = save_benchmark(data)
    print(result["summary"].to_string(index=False))
    print("\nPaired group bootstrap versus RF")
    print(result["paired_comparisons"].to_string(index=False))
    print("\nFeature ablation")
    print(result["ablation"].to_string(index=False))
    print("\nGroup conformal interval estimate")
    print(json.dumps(result["interval_summary"], indent=2))
    print("\nManifest")
    print(json.dumps(result["manifest"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
