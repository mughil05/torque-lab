# TorqueLab architecture

## Before Phase 2

The application was concentrated in two files. `torquelab.py` combined source ingestion, cleaning, feature construction, model fitting, grouped validation, calibration, explainability, inference, and artifact persistence. `app.py` combined artifact compatibility/loading, shared UI helpers, navigation, and all eight workspace implementations in one Streamlit script. This kept the original version straightforward to run, but made module boundaries and independent UI maintenance difficult.

## Current design

```mermaid
flowchart LR
    DB[(Pinned upstream SQLite)] --> SRC[torquelab_ml.source<br/>read, validate, preprocess]
    SRC --> FEAT[torquelab_ml.features<br/>canonical prediction features]
    FEAT --> TRAIN[torquelab_ml.models + training<br/>pipelines and production fit]
    TRAIN --> EVAL[torquelab_ml.evaluation<br/>holdout and grouped CV]
    TRAIN --> CAL[torquelab_ml.calibration<br/>group conformal intervals]
    TRAIN --> EXPL[torquelab_ml.explainability<br/>optional TreeSHAP]
    TRAIN --> BENCH[torquelab_ml.benchmark<br/>nested grouped model selection]
    BENCH --> STATS[cluster bootstrap, paired deltas,<br/>subgroups, ratio ablation, intervals]
    TRAIN --> INFER[torquelab_ml.inference<br/>prediction, support, tuning]
    SRC --> ORCH[torquelab_ml.artifacts<br/>analysis orchestration]
    TRAIN --> ORCH
    EVAL --> ORCH
    CAL --> ORCH
    BENCH --> LOCAL
    ORCH --> LOCAL[(Ignored local artifacts)]
    LOCAL --> LOAD[torquelab_ui.loader<br/>compatibility checks + typed bundle]
    LOAD --> APP[app.py<br/>Streamlit shell and dispatch]
    APP --> UI[torquelab_ui.workspaces<br/>8 focused renderers]
    API[torquelab.py compatibility API / CLI] --> PKG[torquelab_ml package]
    API --> ORCH
    TESTS[Unit tests + source-backed integration test] -.-> PKG
    TESTS -.-> UI
```

### Module responsibilities

- `torquelab_ml.config` holds the canonical paths, target, unit conversions, bounds, feature names, and fixed seed. `ProjectConfig` provides a typed path bundle.
- `source` owns read-only SQLite ingestion, source-field parsing, quality filtering, SI conversion, and nameplate grouping. Schema and database failures use `DataIngestionError`.
- `features` and `models` define the shared prediction-row contract and unchanged sklearn pipelines. `training` owns the production holdout fit and ablation/importance calculations.
- `evaluation`, `calibration`, `explainability`, `inference`, and `benchmark` own metrics, the historical grouped CV, conformal intervals, SHAP, prediction/tuning, and training-only nested benchmark interfaces. `benchmark` verifies the upstream revision and database fingerprint before computation. Nested tuning and outer folds use nameplate groups; calibration groups are disjoint from fit and outer-validation groups. Its artifacts are local-only.
- `artifacts` orchestrates the existing analysis and writes the same local, ignored artifacts. `torquelab_ml.cli` backs the existing `python torquelab.py` command.
- `torquelab.py` remains a compatibility facade for existing imports and scripts. New internal code uses the focused `torquelab_ml` package.
- `torquelab_ui.loader` checks artifact/runtime compatibility and produces the typed `AnalysisBundle`; structured load errors are shown by the app shell.
- `app.py` owns Streamlit setup, sidebar navigation, cached loading, and dispatch. Each module under `torquelab_ui.workspaces` renders one existing workspace. Shared styling, navigation callbacks, and SHAP presentation live in `torquelab_ui.common`.
- `Model Evaluation & Diagnostics` displays the legacy previously inspected holdout as exploratory, then shows nested training-only benchmark tables/visualizations when local benchmark artifacts exist. It never silently launches the longer benchmark during normal app startup.
- `tests/unit` uses synthetic frames and temporary SQLite fixtures. `tests/integration` contains the AppTest that needs the pinned source data and local generated artifacts.

The Phase 2 refactor preserves the source filters and verified cohort fingerprint, feature definitions, grouped seed-42 splits, model hyperparameters, evaluation and calibration methods, artifact names, and prediction behavior. Phase 3 adds an opt-in training-partition benchmark with locally available sklearn candidates and optional boosters; it does not change production model selection. XGBoost, LightGBM, and CatBoost are skipped when not installed. No new default application dependencies or services are added.

## Phase 4 extensions

- `torquelab_ml.benchmark` still owns optional, training-only nested GroupKFold comparisons. The isolated Python 3.12 ARM64 environment added XGBoost, LightGBM, and CatBoost for experiments; they are not production or default UI dependencies. Training and calibration groups remain separated from outer validation groups, and the previously inspected holdout remains excluded from candidate selection.
- `torquelab_ml.inference` now reports marginal range and joint specification support using IQR-scaled numeric nearest-neighbor distances against training-only rows. Its warning signals reduced reliability, not calibrated per-record prediction probabilities. `torquelab_ml.peers` provides deterministic nearest observed records and peer summaries for Predictor, Tuner, and Compare Cars.
- The advanced benchmark evaluates a conservative maximum-residual-per-nameplate interval and an experimental sampled-vehicle-per-group interval. The conservative option stays in production. The narrower alternative is visible in Diagnostics with its lower all-variant group coverage explicitly stated.
- The eight existing `torquelab_ui.workspaces` remain the navigation contract. `common` supplies the shared premium visual style, charts, SHAP presentation, and peer benchmark component; each workspace composes those shared elements with its own filters and analysis.
- Home presents dataset context and marks legacy holdout estimates as previously inspected; Explore Data separates observed tests from model outputs; Tuner labels edits as hypothetical; Method & Data explains provenance, grouped evaluation, similarity, and limits. No external vehicle imagery or dataset/model files were added to the repository.

```mermaid
flowchart LR
    DB[(Pinned local SQLite)] --> SOURCE[Source validation and preprocessing]
    SOURCE --> FEATURES[Canonical features and ratios]
    FEATURES --> MODELS[Production pipelines and saved RF]
    FEATURES --> BENCH[Nested grouped benchmark<br/>optional isolated boosters]
    MODELS --> INFER[Prediction and joint support warnings]
    SOURCE --> PEERS[Deterministic nearest peers]
    INFER --> UI[Eight Streamlit workspaces]
    PEERS --> UI
    BENCH --> DIAG[Diagnostics tables and uncertainty views]
    DIAG --> UI
    MODELS --> LOCAL[(Ignored local artifacts)]
    BENCH --> LOCAL
    LOCAL --> LOADER[Compatibility checked loader]
    LOADER --> UI
    TESTS[Unit and source integration tests] -.-> FEATURES
    TESTS -.-> BENCH
    TESTS -.-> PEERS
    TESTS -.-> UI
```
