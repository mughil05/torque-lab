"""Accessible methodology, provenance, and limitation explanations."""
from __future__ import annotations

import json

import streamlit as st

from ..context import AnalysisBundle
from torquelab_ml.config import ROOT


def render(analysis: AnalysisBundle) -> None:
    data = analysis["data"]
    manifest = analysis["manifest"]
    split = analysis["split"]
    prep = manifest["preparation"]
    demo_mode = analysis["demo_mode"]
    lock = json.loads((ROOT / "reproducibility.json").read_text(encoding="utf-8"))
    st.markdown("## Method & data")
    st.markdown('<p class="section-note">A plain-language guide to TorqueLab’s data, validation, model behavior, and limits.</p>', unsafe_allow_html=True)
    overview = st.columns(4)
    overview[0].metric("Generated examples" if demo_mode else "Verified records", f"{len(data):,}")
    overview[1].metric("Synthetic families" if demo_mode else "Nameplate families", f"{data.group_key.nunique():,}")
    overview[2].metric("Target", "Demo 0–60" if demo_mode else "Measured 0–60 mph")
    overview[3].metric("Missing-value fill", "None")

    method_tab, benchmark_tab, provenance_tab, limitations_tab = st.tabs(
        ["How it works", "Evaluation", "Provenance", "Limitations"]
    )
    with method_tab:
        if demo_mode:
            st.markdown("### Synthetic demo data")
            st.write("The demo generator creates fictional vehicle-like specifications with fixed seed 2025. It generates 72 synthetic nameplate families and three variants per family. A documented, deterministic formula plus seeded noise creates the example target. No real vehicle records or source observations are loaded.")
            st.write("Feature conversion, Random Forest prediction, grouping, diagnostics, and intervals use the same application pipeline. Demo metrics measure agreement with the generator’s formula; they say nothing about real vehicle performance.")
        else:
            st.markdown("### Source test target")
            st.write("Each target is the published 0–60 mph result from Car and Driver's dedicated `zero_to_60_mph` field. The cohort keeps records only when propulsion is exactly Petrol and the source list is exactly Car & Driver. It does not combine 0–62 mph, 0–100 km/h, converted values, or mixed-source records.")
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### Feature preparation")
            st.write("Torque is converted from lb-ft to N·m and curb weight from lb to kg. Power-to-weight and torque-to-weight are expressed per 1,000 kg. Drivetrain is one-hot encoded. Incomplete or implausible rows are dropped whole; there is no imputation.")
        with right:
            st.markdown("#### Prediction behavior")
            st.write("The user-facing production model is the existing Random Forest. The model estimates acceleration from specifications. It does not simulate tire grip, gearing, launch control, weather, surface, or driver technique.")
        st.markdown("#### Deterministic nearest-peer rule")
        st.write("Comparable examples are ranked by Euclidean distance over horsepower, torque, and weight after each dimension is divided by its cohort interquartile range. A drivetrain mismatch adds a fixed 0.75 distance penalty. Ties resolve deterministically by make, model, year, then ID. Similarity is descriptive, not a promise that vehicles share test conditions.")
    with benchmark_tab:
        if demo_mode:
            st.markdown("### Demo pipeline check")
            st.write(f"The generated examples split into {split['train_rows']:,} training rows and {split['test_rows']:,} demonstration rows. Nameplate families remain grouped. These are software demonstration results, not source-data model estimates.")
            st.info("The historical source-data holdout was previously inspected during development. It is not fresh or untouched; demo-mode evaluation does not replace it.")
        else:
            st.markdown("### Grouped evaluation")
            st.write(f"The legacy seed-{split['random_seed']} 80/20 GroupShuffleSplit keeps nameplate families together. It produced {split['train_rows']:,} training rows and {split['test_rows']:,} holdout rows with {split['overlapping_groups']} shared groups.")
            st.warning("The fixed holdout was inspected during development. Its historical metrics are exploratory and are not a fresh, untouched test result.")
        benchmark = analysis.get("benchmark_summary")
        if benchmark is not None and not benchmark.empty:
            st.dataframe(benchmark.round(4), use_container_width=True, hide_index=True)
        st.write("Nested grouped benchmarking selects models only inside folds of the original training partition. Cluster bootstrap resamples nameplates. SHAP and feature ablations explain predictive behavior; they do not estimate mechanical causal effects.")
    with provenance_tab:
        if demo_mode:
            st.markdown("### Synthetic provenance")
            st.write("Generator: `torquelab_ml.synthetic_demo`, seed 2025. The fingerprint below identifies the generated CSV representation for this runtime.")
            st.code(f"Synthetic fingerprint: {manifest['dataset_sha256']}", language="text")
            st.write("Switch to Authorized local dataset only after acquiring source data under rights that permit your use, and verify it against `reproducibility.json`.")
        else:
            st.markdown("### Locked source and local fingerprint")
            st.write(f"Source repository: `{lock['source_repository']}`")
            st.write(f"Upstream revision: `{lock['source_revision']}`")
            st.code(f"Database SHA-256: {manifest['dataset_sha256']}", language="text")
            st.write("`python verify_reproducibility.py` checks the upstream Git revision and SQLite content hash against `reproducibility.json`.")
        st.write("The prepared data contain {rows:,} records and {groups:,} groups. Preparation exclusions are recorded in the run manifest.".format(rows=len(data), groups=data.group_key.nunique()))
        with st.expander("Preparation counts and split details"):
            st.json({"preparation": prep, "grouped_split": split})
    with limitations_tab:
        st.markdown("### What not to infer")
        st.write("A model prediction is not an observed test. Peer comparisons do not guarantee equivalent tires, driveline setup, test conditions, or model year. Tuner scenarios change specifications in a statistical model; they are not guaranteed real-world improvements and do not account for safety, durability, emissions, or component constraints.")
        st.write("Out-of-distribution warnings compare individual feature ranges and joint distance to training configurations. They indicate reduced support, not a calibrated probability of error. Conformal coverage is marginal under exchangeability assumptions and may vary across subgroups.")
        st.markdown("### Redistribution status")
        st.error("The source repository credits third-party data providers, but a blanket license to redistribute the compiled vehicle database has not been verified. Do not publish source databases, derived vehicle rows, source-derived benchmark reports, or trained models until rights are resolved.")
        st.write("The TorqueLab code license does not grant rights to third-party source data. See the project README for the code-only release policy and authorized local setup.")
        if not demo_mode:
            st.write("Data exclusions in this prepared cohort: " + ", ".join(f"{name.replace('_', ' ')}: {count:,}" for name, count in prep.items() if isinstance(count, int) and name not in {"clean_rows", "total_source_rows", "exact_source_gasoline_pool", "unique_nameplate_groups"}) + ".")
