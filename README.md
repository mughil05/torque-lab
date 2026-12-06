# TorqueLab

**A reproducible vehicle performance analytics app built with Python, scikit-learn, Streamlit, and grouped model evaluation.**

Source-backed TorqueLab analyses examine how vehicle specifications relate to published 0–60 mph test times. The application opens in a seeded synthetic demo by default. It includes eight Streamlit workspaces, a Random Forest predictor with reliability warnings and group-calibrated intervals, deterministic vehicle comparisons, interactive what-if scenarios, and grouped benchmarking tools. The synthetic examples and targets are fictional and are not evidence of real-vehicle prediction performance.

> Predictions are statistical estimates, not measured test results or mechanical simulations. Tuner scenarios do not guarantee real-world gains.

## Portfolio highlights

- Eight focused workspaces: Home, Predictor, Tuner, Explore Data, Compare Cars, Leaderboards, Model Evaluation & Diagnostics, and Method & Data.
- Modular pipeline for data ingestion, feature engineering, grouped splitting, model training, evaluation, calibration, explainability, and inference.
- Deterministic nearest peers use IQR-scaled horsepower, torque, and weight with a drivetrain mismatch penalty and stable tie breaking.
- Joint and per-feature support checks flag inputs with reduced training support.
- CI runs unit tests and Ruff on Python 3.10, 3.11, and 3.12. Source-data integration tests require an authorized local dataset.

## Architecture

```mermaid
flowchart LR
    A[Authorized local source] --> B[Ingestion and validation]
    B --> C[Feature engineering]
    C --> D[Grouped split]
    D --> E[Training and model selection]
    E --> F[Evaluation and diagnostics]
    E --> G[Calibration and explainability]
    F --> H[Analysis bundle]
    G --> H
    I[Synthetic demo generator] --> C
    H --> J[Streamlit application]
    J --> K[Eight workspaces]
```

Core modules live in `torquelab_ml/`; Streamlit rendering lives in `torquelab_ui/`. `app.py` selects the data mode and passes a typed analysis bundle to the workspace renderers. See [ARCHITECTURE.md](ARCHITECTURE.md) for module responsibilities and the detailed flow.

## Run the synthetic demo

Python 3.10–3.12 are supported by the checked-in CI matrix. The pinned environment below is the reference setup.

```bash
git clone https://github.com/mughil05/torque-lab.git
cd torque-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
streamlit run app.py
```

Choose **Synthetic demo** in the sidebar (the default). The app generates fictional vehicle-like examples in memory using seed 2025 and labels generated targets throughout the interface. No source database or trained artifact is needed. Data and models are not written by the demo path. The demo's generated targets are used to exercise the software and evaluation flow only; demo metrics do not describe observed vehicles or production accuracy.

The reviewer environment in `requirements-dev.txt` includes the pinned runtime, pytest, and Ruff. Run the same deterministic generator and unit checks with:

```bash
python -m pytest
ruff check .
```

## Data rights and authorized local use

The root [LICENSE](LICENSE) applies to TorqueLab's original code. It does not grant redistribution rights for third-party datasets or model artifacts.

The upstream [car-performance-comparison project](https://github.com/geoffmyers/car-performance-comparison) identifies its program license and credits multiple data sources, including Car and Driver, Wikipedia, EPA, Kaggle, and Autoevolution. A repository's code license and public accessibility do not establish a blanket license for its compiled data. TorqueLab has not verified permission to redistribute that database, derived vehicle rows, source-derived benchmark reports, screenshots containing real source records, or trained models. Those files remain excluded from Git. The original source's [Car and Driver contact page](https://www.caranddriver.com/about/a15064611/contact-us/) lists a contact for print and online permissions; seek clarification from relevant rights holders before any redistribution.

For an authorized local copy, first obtain the exact pinned upstream revision and database under terms that permit your use. Then verify it without copying it into a release:

```bash
python verify_reproducibility.py \
  --source-dir /absolute/path/to/authorized/checkout \
  --database /absolute/path/to/authorized/car-performance-data.db
```

The verifier checks the source revision and SQLite SHA-256 in `reproducibility.json`. Use the **Authorized local dataset** mode only after verification. If you independently confirm the necessary rights and want the helper to fetch the pinned source, run `python prepare_source.py --rights-confirmed`; this explicit flag does not itself determine whether your use is legally permitted. The application may then create local analysis artifacts under ignored `artifacts/`.

## Data and model methodology

For source-backed analysis, TorqueLab uses the dedicated `zero_to_60_mph` measure and retains rows marked Petrol with source exactly Car & Driver. It converts torque and weight to SI units, derives power-to-weight and torque-to-weight, one-hot encodes drivetrain, and drops incomplete or implausible rows rather than imputing values. Nameplate groups stay together during the existing 80/20 grouped split.

The production model remains the original Random Forest. Phase 4 compared it with XGBoost, LightGBM, CatBoost, Ridge, ElasticNet, and HistGradientBoosting using three-by-three nested grouped cross-validation, bounded training-only search, and the original training partition. CatBoost had the lowest point estimate, but paired group-bootstrap uncertainty did not establish a reliable improvement over Random Forest. Random Forest therefore remains the conservative production choice. Full numeric source-derived benchmark, holdout, subgroup, and calibration summaries remain in ignored local artifacts and are omitted from this code-only release until rights for derived results are confirmed.

The nested grouped out-of-fold comparison uses only the original training partition. The historical grouped holdout was already inspected during development; it is exploratory and must not be described as a fresh, untouched test. Do not compare that holdout directly with training-only cross-validation as if both were independent final evaluations.

Conformal intervals use calibration groups that are separate from model fitting. The conservative maximum-per-nameplate method targets coverage of all variants in a new nameplate and produces wider intervals than a random-vehicle marginal method. The narrower sampled-vehicle variant is experimental and does not promise coverage for every vehicle in a group. Coverage is marginal under exchangeability assumptions and can differ by subgroup. Intervals are not individual guarantees.

Benchmark fitting and single-prediction latency are measured separately. Numeric source-data benchmark and latency summaries are omitted from this code-only release pending rights review. Timing depends on hardware, software versions, and cache state; a cold synthetic-demo first-render measurement is not claimed here.

## Reproducibility and testing

`reproducibility.json` pins the source repository, revision, local database path, and dataset SHA-256. The verifier reports a mismatch without rewriting source data. The synthetic demo is seed-fixed and does not depend on that source. Tests under `tests/unit/` run without the upstream database; marked tests under `tests/integration/` require the authorized source and generated local artifacts.

```bash
python verify_reproducibility.py --source-dir /path/to/authorized/checkout --database /path/to/authorized/database.db
python torquelab.py  # creates local, ignored analysis artifacts from the authorized dataset
python -m pytest
python -m pytest tests/integration -m integration
ruff check .
```

CI runs the independent unit suite and Ruff on the supported Python versions. Integration tests are intentionally source-dependent and are not run in public CI.

## Limitations

- The source database's redistribution rights remain unresolved; this repository is prepared as code-only with deterministic synthetic demo data.
- The historical holdout has been inspected and is not an untouched final test set.
- The model estimates associations from vehicle specifications; it does not model launch conditions, tires, gearing, weather, surface, or drivers, and feature importance is not causal evidence.
- Coverage and errors can vary across vehicle classes and operating ranges. Out-of-distribution warnings indicate reduced support, not a probability of error.
- Tuning sliders are hypothetical inputs and have no mechanical safety, durability, emissions, or performance guarantees.

## License

TorqueLab's original code is licensed under MIT. Third-party data and model redistribution rights are separate and remain subject to their respective terms. See [LICENSE](LICENSE) and the data-rights section above.
