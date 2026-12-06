"""Model Evaluation & Diagnostics workspace renderer."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ..context import AnalysisBundle
from torquelab_ml import TARGET, model_error_diagnostics


def render(analysis: AnalysisBundle) -> None:
    results = analysis
    data = analysis["data"]
    metrics = analysis["metrics"]
    importance = analysis["importance"]
    ablation = analysis["ablation"]
    predictions = analysis["predictions"]
    split = analysis["split"]
    if analysis["demo_mode"]:
        _render_synthetic_demo(analysis)
        return

    eval_metrics = [
        ("Clean records", f"{len(data):,}", "Verified gasoline test rows"),
        ("Train / holdout", f"{split['train_rows']:,} / {split['test_rows']:,}", "Rows · grouped by nameplate"),
        ("Families held out", f"{split['test_groups']:,}", "No train/test group overlap"),
        ("Median measured 0–60", f"{data[TARGET].median():.2f} s", "Observed clean-cohort target"),
    ]
    st.markdown('<div class="metric-grid">' + ''.join(
        f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-caption">{caption}</div></div>'
        for label, value, caption in eval_metrics
    ) + '</div>', unsafe_allow_html=True)

    st.markdown("## Previously inspected holdout comparison")
    st.markdown('<p class="section-note">Exploratory results on the fixed grouped split already inspected during project development. They are not a fresh test-set estimate. Lower MAE and RMSE are better; higher R² is better.</p>', unsafe_allow_html=True)
    left, right = st.columns([1.2, .8], gap="large")
    with left:
        display_metrics = metrics.copy()
        for column in ["MAE (s)", "RMSE (s)", "R²"]:
            display_metrics[column] = display_metrics[column].map(lambda x: f"{x:.3f}")
        st.dataframe(display_metrics, use_container_width=True, hide_index=True)
    st.caption(f"Previously inspected holdout · target mean {split['target_test_mean_s']:.2f}s · SD {split['target_test_sd_s']:.2f}s · seed {split['random_seed']}")
    with right:
        st.markdown("#### Prediction error by model")
        error_df = predictions[["zero_to_sixty_s"]].copy()
        for model in metrics["Model"]:
            error_df[model] = (predictions[model] - predictions["zero_to_sixty_s"]).abs()
        error_plot = error_df.drop(columns="zero_to_sixty_s").mean().rename("Mean absolute error (s)").rename_axis("Model").reset_index()
        error_chart = alt.Chart(error_plot).mark_bar(color="#f4a340").encode(
            x=alt.X("Mean absolute error (s):Q", title="Mean absolute error (s)"),
            y=alt.Y("Model:N", sort="-x", title=None),
            tooltip=["Model:N", alt.Tooltip("Mean absolute error (s):Q", format=".3f")],
        ).properties(height=180)
        st.altair_chart(error_chart, use_container_width=True)

    st.markdown("## Does each input family help?")
    st.markdown('<p class="section-note">Leave-one-family-out test: positive changes mean removing that family raised MAE or lowered R² versus the full linear model.</p>', unsafe_allow_html=True)
    a, b = st.columns([1.1, .9], gap="large")
    with a:
        st.dataframe(ablation.style.format({
            "MAE without family (s)": "{:.3f}",
            "MAE increase vs full (s)": "{:+.3f}",
            "R² without family": "{:.3f}",
            "R² change vs full": "{:+.3f}",
        }), use_container_width=True, hide_index=True)
    with b:
        chart = ablation.set_index("Removed feature family")[["MAE increase vs full (s)"]]
        ablation_plot = chart.reset_index()
        ablation_chart = alt.Chart(ablation_plot).mark_bar(color="#8db7e2").encode(
            x=alt.X("MAE increase vs full (s):Q", title="MAE increase vs full (s)"),
            y=alt.Y("Removed feature family:N", sort="-x", title=None),
            tooltip=["Removed feature family:N", alt.Tooltip("MAE increase vs full (s):Q", format="+.3f")],
        ).properties(height=180)
        st.altair_chart(ablation_chart, use_container_width=True)
    st.markdown("#### Random forest permutation importance")
    st.markdown('<p class="section-note">Holdout MAE increase after shuffling one input column. Correlated features can share importance.</p>', unsafe_allow_html=True)
    importance_plot = importance.sort_values("MAE increase when shuffled (s)").copy()
    importance_chart = alt.Chart(importance_plot).mark_bar(color="#f4a340").encode(
        x=alt.X("MAE increase when shuffled (s):Q", title="MAE increase when shuffled (s)"),
        y=alt.Y("Feature:N", sort="-x", title=None),
        tooltip=["Feature:N", alt.Tooltip("MAE increase when shuffled (s):Q", format="+.3f")],
    ).properties(height=260)
    st.altair_chart(importance_chart, use_container_width=True)

    st.markdown("## Actual vs predicted")
    chosen_model = st.selectbox("Model", metrics["Model"].tolist(), key="overview_model")
    plot_data = predictions[["zero_to_sixty_s", chosen_model]].rename(columns={"zero_to_sixty_s": "Measured 0–60 (s)", chosen_model: "Predicted 0–60 (s)"})
    st.scatter_chart(plot_data, x="Measured 0–60 (s)", y="Predicted 0–60 (s)", color="#f4a340", height=330)
    st.caption("Points near the diagonal are closer to the measured result. Values shown here are exploratory predictions for the previously inspected holdout.")

    st.markdown("## Model Error Explorer")
    st.caption("Exploratory diagnostics calculated from the fixed, previously inspected holdout predictions.")
    diagnostics = model_error_diagnostics(predictions)
    diag_left, diag_right = st.columns(2)
    with diag_left:
        st.markdown("#### Predicted vs actual · Random Forest")
        error_frame = diagnostics["predictions"]
        point = alt.Chart(error_frame).mark_circle(size=55, opacity=.65, color="#4da3ff").encode(
            x=alt.X("actual_s:Q", title="Actual 0–60 (s)"),
            y=alt.Y("predicted_s:Q", title="Predicted 0–60 (s)"),
            tooltip=["manufacturer:N", "model:N", "year:N", alt.Tooltip("actual_s:Q", format=".2f"), alt.Tooltip("predicted_s:Q", format=".2f")],
        )
        lo = min(error_frame["actual_s"].min(), error_frame["predicted_s"].min())
        hi = max(error_frame["actual_s"].max(), error_frame["predicted_s"].max())
        diagonal = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(color="#f4a340", strokeDash=[5, 4]).encode(x="x:Q", y="y:Q")
        st.altair_chart((point + diagonal).properties(height=300), use_container_width=True)
    with diag_right:
        st.markdown("#### Residual distribution")
        residual_chart = alt.Chart(diagnostics["predictions"]).mark_bar(color="#c084fc").encode(
            x=alt.X("residual_s:Q", bin=alt.Bin(maxbins=24), title="Prediction − actual (s)"),
            y=alt.Y("count():Q", title="Held-out vehicles"),
            tooltip=[alt.Tooltip("count():Q", title="Vehicles")],
        ).properties(height=300)
        st.altair_chart(residual_chart, use_container_width=True)
    group_left, group_right = st.columns(2)
    with group_left:
        st.markdown("#### MAE by drivetrain")
        st.dataframe(diagnostics["by_drivetrain"].round(3), use_container_width=True, hide_index=True)
    with group_right:
        st.markdown("#### MAE by horsepower range")
        st.dataframe(diagnostics["by_horsepower"].round(3), use_container_width=True, hide_index=True)
    st.markdown("#### Ten largest absolute errors")
    largest = diagnostics["largest_errors"].rename(columns={
        "actual_s": "Actual 0–60 (s)", "predicted_s": "Predicted 0–60 (s)",
        "absolute_error_s": "Absolute error (s)",
    })
    st.dataframe(largest.round(3), use_container_width=True, hide_index=True)
    st.markdown("### Five-fold grouped cross-validation · training partition only")
    st.caption("Each fold refits preprocessing independently. The previously inspected holdout is excluded from this training-partition CV; do not interpret it as a fresh untouched final test.")
    st.dataframe(results["cv_summary"].round(3), use_container_width=True, hide_index=True)
    with st.expander("Fold-level CV results"):
        st.dataframe(results["cv_folds"].round(3), use_container_width=True, hide_index=True)
    st.markdown("### Group-calibrated interval check")
    calibration_meta = results["calibration_manifest"]
    interval_cols = st.columns(3)
    interval_cols[0].metric("Nominal coverage", f"{calibration_meta['coverage']:.0%}")
    interval_cols[1].metric("Previously inspected holdout coverage", f"{calibration_meta['holdout_empirical_coverage']:.1%}",
                            help="Exploratory empirical result; this holdout was already inspected during prior development.")
    interval_cols[2].metric("Mean interval width", f"{calibration_meta['holdout_mean_interval_width_s']:.2f} s")
    st.caption("Coverage is evaluated for the separate calibration Random Forest. Its interval must not be interpreted as an interval around the original production Random Forest estimate.")

    st.markdown("### Advanced grouped benchmark")
    benchmark = results.get("benchmark_summary")
    if benchmark is None:
        st.info("Training-only nested benchmark results are not present yet. Run `python -m torquelab_ml.benchmark` after verifying the locked local source to generate local, ignored benchmark artifacts.")
    else:
        st.caption("Nested grouped cross-validation uses only the original training partition. The previously inspected legacy holdout is excluded; estimates are predictive associations, not causal effects.")
        st.dataframe(benchmark.round(4), use_container_width=True, hide_index=True)
        paired = results.get("benchmark_paired")
        if paired is not None and not paired.empty:
            st.markdown("#### Paired group-bootstrap comparisons vs production RF")
            st.dataframe(paired.round(4), use_container_width=True, hide_index=True)
        ablation = results.get("benchmark_ablation")
        if ablation is not None and not ablation.empty:
            st.markdown("#### Physically motivated feature ablation")
            st.dataframe(ablation.round(4), use_container_width=True, hide_index=True)
        residual_table = results.get("benchmark_residuals")
        if residual_table is not None and not residual_table.empty:
            st.markdown("#### Out-of-fold error by vehicle subgroup (n ≥ 10)")
            chart = alt.Chart(residual_table).mark_bar().encode(
                x=alt.X("MAE (s):Q", title="Mean absolute error (s)"),
                y=alt.Y("Subgroup:N", sort="-x"),
                color="Dimension:N",
                tooltip=["Model:N", "Dimension:N", "Subgroup:N", "Rows:Q", alt.Tooltip("MAE (s):Q", format=".3f")],
            ).properties(height=350)
            st.altair_chart(chart, use_container_width=True)
        interval_summary = results.get("benchmark_interval_summary", {})
        if interval_summary:
            st.markdown("#### Group-calibrated uncertainty · nested folds")
            cols = st.columns(3)
            cols[0].metric("Nominal coverage", f"{interval_summary.get('nominal_coverage', 0):.0%}")
            cols[1].metric("Observed row coverage", f"{interval_summary.get('empirical_row_coverage', 0):.1%}")
            cols[2].metric("Mean interval width", f"{interval_summary.get('mean_interval_width_s', 0):.2f} s")
            st.caption("Calibration uses separate nameplate groups within each outer training fold. Group-level dependence limits the interpretation of nominal marginal coverage.")
            interval_methods = results.get("benchmark_interval_methods")
            if interval_methods is not None and not interval_methods.empty:
                st.markdown("##### Calibration score comparison")
                st.dataframe(interval_methods.round(3), use_container_width=True, hide_index=True)
                st.caption("Maximum-per-nameplate intervals target all-vehicle group coverage. The narrower one-sampled-vehicle-per-group alternative targets marginal coverage for a random vehicle from a new group; it does not promise coverage for every vehicle in that nameplate.")
            interval_subgroups = results.get("benchmark_interval_subgroups")
            if interval_subgroups is not None and not interval_subgroups.empty:
                st.dataframe(interval_subgroups.round(3), use_container_width=True, hide_index=True)
        ood = results.get("benchmark_ood")
        if ood is not None and not ood.empty:
            st.markdown("#### Numeric training-range extrapolation flags")
            st.dataframe(ood, use_container_width=True, hide_index=True)
        shap = results.get("benchmark_shap")
        if shap is not None and not shap.empty:
            st.markdown("#### SHAP comparison")
            st.caption("Tree SHAP is used when the estimator supports it; otherwise deterministic permutation SHAP is used. Correlated features share attribution; these values describe model behavior, not causal effects.")
            st.dataframe(shap.sort_values(["Model", "Mean absolute SHAP"], ascending=[True, False]).round(4), use_container_width=True, hide_index=True)


def _render_synthetic_demo(analysis: AnalysisBundle) -> None:
    """Show generated-target diagnostics without presenting source metrics as demo data."""
    data = analysis["data"]
    predictions = analysis["predictions"]
    metrics = analysis["metrics"]
    split = analysis["split"]
    st.markdown("## Synthetic demo diagnostics")
    st.warning("Every target here is generated by the deterministic demo formula. These charts verify the evaluation path; they are not real vehicle metrics.")
    cols = st.columns(4)
    cols[0].metric("Generated examples", f"{len(data):,}")
    cols[1].metric("Synthetic groups", f"{data.group_key.nunique():,}")
    cols[2].metric("Training / demo split", f"{split['train_rows']:,} / {split['test_rows']:,}")
    cols[3].metric("Group overlap", str(split["overlapping_groups"]))
    st.markdown("### Synthetic formula fit")
    st.caption("Demonstration split from generated records; the fixed source holdout is not loaded in this mode.")
    st.dataframe(metrics.round(3), use_container_width=True, hide_index=True)
    st.markdown("### Generated target vs model estimate")
    model = st.selectbox("Model", metrics["Model"].tolist(), key="demo_overview_model")
    plot = predictions[[TARGET, model]].rename(columns={TARGET: "Generated target (s)", model: "Model estimate (s)"})
    st.scatter_chart(plot, x="Generated target (s)", y="Model estimate (s)", color="#d9a65c", height=330)
    st.markdown("### Grouped cross-validation · generated training partition")
    st.dataframe(analysis["cv_summary"].round(3), use_container_width=True, hide_index=True)
    st.markdown("### Feature ablation on generated formula")
    st.dataframe(analysis["ablation"].round(3), use_container_width=True, hide_index=True)
