"""Home workspace renderer."""
from __future__ import annotations

import pandas as pd
import altair as alt

from ..context import AnalysisBundle
from torquelab_ml import TARGET

import streamlit as st
from ..common import navigate_to


def render(analysis: AnalysisBundle) -> None:
    data = analysis["data"]
    manifest = analysis["manifest"]
    summary = analysis["manifest"]["preparation"]
    demo_mode = bool(analysis.get("demo_mode", False))

    st.markdown('<div class="eyebrow">TORQUELAB / PERFORMANCE ANALYTICS</div>', unsafe_allow_html=True)
    st.title("TorqueLab")
    st.markdown(f"""
    <div class="hero">
      <div class="eyebrow">{"SYNTHETIC DEMO" if demo_mode else "SOURCE DATA"} · GROUPED VALIDATION · MODEL INSIGHT</div>
      <h1 style="margin:.55rem 0">What makes a car fast?</h1>
      <p>{"Explore TorqueLab with seeded fictional specifications and generated targets. Demo scores are not real-vehicle performance claims." if demo_mode else "TorqueLab uses source-verified vehicle specifications to estimate 0–60 mph performance. Explore observed test results, compare vehicles, and inspect model behavior."}</p>
    </div>
    """, unsafe_allow_html=True)
    model_metadata = pd.DataFrame(manifest["models"]).set_index("Model")
    best_metric = model_metadata.loc["Random forest"]
    cv_summary = analysis.get("benchmark_summary")
    rf_cv = None if cv_summary is None else cv_summary.loc[
        cv_summary["Model"].eq("Random forest (production baseline)")
    ]
    cv_mae = (f"{best_metric['MAE (s)']:.3f} s" if demo_mode else
              ("—" if rf_cv is None or rf_cv.empty else f"{rf_cv.iloc[0]['MAE (s)']:.3f} s"))
    home_metrics = [
        ("Synthetic demo · RF" if demo_mode else "Production model · RF", cv_mae,
         "Synthetic demo split · not real performance" if demo_mode else ("Nested grouped CV · training partition" if cv_mae != "—" else "Benchmark report not generated")),
        ("Generated examples" if demo_mode else "Vehicle records", f"{summary['clean_rows']:,}",
         "Fictional, deterministic rows" if demo_mode else "Source-verified gasoline cohort"),
        ("Synthetic families" if demo_mode else "Nameplate families", f"{data['group_key'].nunique():,}",
         "Generated groups stay within folds" if demo_mode else "Variants stay within one split"),
        ("Synthetic target median" if demo_mode else "Median measured 0–60", f"{data[TARGET].median():.2f} s",
         "Generated formula + seeded noise" if demo_mode else "Observed source test times"),
    ]
    st.markdown('<div class="metric-grid">' + ''.join(
        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-caption">{note}</div></div>'
        for label, value, note in home_metrics
    ) + '</div>', unsafe_allow_html=True)

    st.markdown("## Performance signal")
    left, right = st.columns([1.35, .65], gap="large")
    with left:
        signal = data[["power_hp_per_1000kg", TARGET, "manufacturer", "model", "year", "drivetrain"]].rename(
            columns={"power_hp_per_1000kg": "Power-to-weight (hp / 1,000 kg)", TARGET: "Generated target (s)" if demo_mode else "Observed 0–60 (s)"}
        )
        plot = alt.Chart(signal).mark_circle(size=62, opacity=.7, color="#d9a65c").encode(
            x=alt.X("Power-to-weight (hp / 1,000 kg):Q", title="Power-to-weight (hp / 1,000 kg)"),
            y=alt.Y(f"{'Generated target' if demo_mode else 'Observed 0–60'} (s):Q", title="Generated target (s)" if demo_mode else "Measured 0–60 (s)"),
            tooltip=["manufacturer:N", "model:N", "year:N", "drivetrain:N",
                     alt.Tooltip("Power-to-weight (hp / 1,000 kg):Q", format=".1f"),
                     alt.Tooltip(f"{'Generated target' if demo_mode else 'Observed 0–60'} (s):Q", format=".2f")],
        ).properties(height=300)
        st.altair_chart(plot, use_container_width=True)
        st.caption("Synthetic formula relationship; it is generated, descriptive, and not a mechanical causal effect." if demo_mode else "Observed source tests; the relationship is descriptive and does not imply that a ratio change causes a particular acceleration change.")
    with right:
        st.markdown("#### Model context")
        st.metric("Synthetic RF MAE" if demo_mode else "Historical RF holdout MAE", f"{best_metric['MAE (s)']:.3f} s",
                  help="Generated demonstration result only; it is not real-vehicle performance." if demo_mode else "Previously inspected grouped holdout; historical exploratory result, not a fresh test estimate.")
        st.metric("Synthetic RF R²" if demo_mode else "Historical RF R²", f"{best_metric['R²']:.3f}",
                  help="Generated demonstration result only; it is not real-vehicle performance." if demo_mode else "Previously inspected grouped holdout; do not treat as untouched test performance.")
        if rf_cv is not None and not rf_cv.empty:
            st.write(f"Training-only nested CV MAE fold SD: **{rf_cv.iloc[0]['MAE fold SD (s)']:.3f} s**.")
        st.caption("The production model remains Random Forest. Demo scores are separate from source-data benchmarks." if demo_mode else "Production remains the existing Random Forest. Benchmark estimates and observed vehicle results are shown separately.")

    st.markdown("## Featured vehicles")
    st.caption("Generated fictional examples; the displayed target follows the demo generator formula." if demo_mode else "A few source records from the cleaned cohort. Specifications and measured times are shown as sourced.")
    feature_patterns = [
        ("Ford Mustang", "mustang"), ("Chevrolet Corvette", "corvette"),
        ("Porsche 911", r"\b911\b"), ("BMW M models", r"\bM[34]\b|M[34] Series"),
    ]
    featured = []
    ordered_data = data.sort_values([TARGET, "manufacturer", "model", "year", "car_id"], kind="mergesort")
    if demo_mode:
        featured = [(f"Synthetic example {i + 1}", row) for i, (_, row) in enumerate(ordered_data.head(4).iterrows())]
    for label, pattern in ([] if demo_mode else feature_patterns):
        match = ordered_data[ordered_data["model"].astype(str).str.contains(pattern, case=False, regex=True, na=False)]
        if "BMW" in label:
            match = match[match["manufacturer"].astype(str).str.contains("BMW", case=False, na=False)]
        if not match.empty:
            featured.append((label, match.iloc[0]))
    if featured:
        cols = st.columns(min(4, len(featured)))
        for index, (family, vehicle) in enumerate(featured):
            label = f"{vehicle['manufacturer']} {vehicle['model']} · {vehicle['year']} · {vehicle['car_id']}"
            with cols[index % len(cols)]:
                with st.container(border=True):
                    st.markdown(f"#### {family}")
                    st.markdown(f"**{vehicle['manufacturer']} {vehicle['model']}** · {vehicle['year']}")
                    st.caption(f"{vehicle['power_hp']:.0f} hp · {vehicle['drivetrain']} · {'generated target' if demo_mode else 'measured'} {vehicle[TARGET]:.2f} s")
                    st.button("Tune this vehicle", key=f"home_tune_{vehicle['car_id']}", use_container_width=True,
                              on_click=navigate_to, args=("Performance Tuner", label))
                    options = data.apply(lambda row: f"{row['manufacturer']} {row['model']} · {row['year']} · {row['car_id']}", axis=1)
                    other = next((option for option in options if option != label), label)
                    st.button("Compare this vehicle", key=f"home_compare_{vehicle['car_id']}", use_container_width=True,
                              on_click=navigate_to, args=("Compare Cars", None, (label, other)))
    else:
        st.info("Featured examples are not available in the current cleaned cohort. Explore the complete source-verified data instead.")

    st.markdown("## Go to a workspace")
    nav = st.columns(4)
    for col, label, destination in zip(nav, ["Predict a 0–60 time", "Tune a vehicle", "Explore records", "Compare cars"],
                                      ["Performance Predictor", "Performance Tuner", "Explore Data", "Compare Cars"]):
        col.button(label, key=f"home_nav_{destination}", use_container_width=True,
                   on_click=navigate_to, args=(destination,))
