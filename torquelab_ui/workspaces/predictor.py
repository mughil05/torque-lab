"""Performance Predictor workspace renderer."""
from __future__ import annotations

from ..context import AnalysisBundle

import streamlit as st
from ..common import render_peer_benchmark, show_shap
from torquelab_ml import TARGET
from torquelab_ml import input_reliability
from torquelab_ml import predict_vehicle
from torquelab_ml import predict_with_conformal_interval
from torquelab_ml import prediction_frame
import pandas as pd


def render(analysis: AnalysisBundle) -> None:
    results = analysis
    data = analysis["data"]
    support = analysis["input_support"]
    demo_mode = analysis["demo_mode"]

    st.markdown("## Performance Predictor")
    st.markdown('<p class="section-note">Enter an illustrative vehicle configuration to estimate 0–60 mph acceleration. Defaults are rounded example inputs, not specifications for a particular real vehicle; inputs are not added to training data.</p>', unsafe_allow_html=True)
    coverage = st.selectbox("Prediction interval coverage", [0.80, 0.90, 0.95], index=1,
                            format_func=lambda value: f"{value:.0%}", key="prediction_coverage")
    with st.form("predict_vehicle"):
        c1, c2, c3 = st.columns(3)
        hp = c1.number_input("Horsepower (hp)", min_value=50.0, max_value=2500.0, value=300.0, step=10.0)
        torque_lb_ft = c2.number_input("Torque (lb-ft)", min_value=1.0, max_value=3000.0, value=310.0, step=10.0)
        weight_lb = c3.number_input("Curb weight (lb)", min_value=1000.0, max_value=10000.0, value=3850.0, step=25.0)
        drivetrain = st.selectbox("Drivetrain", ["FWD", "RWD", "AWD", "4WD"], index=2)
        submitted = st.form_submit_button("Estimate acceleration", use_container_width=True)
    if submitted:
        st.session_state["predictor_has_result"] = True
    if submitted or st.session_state.get("predictor_has_result", False):
        try:
            torque_nm = torque_lb_ft * 1.3558179483
            weight_kg = weight_lb * 0.45359237
            row = prediction_frame(hp, torque_nm, weight_kg, drivetrain)
            reliability = input_reliability(support, row)
            if reliability["is_out_of_distribution"]:
                st.warning("Reliability warning: outside the central 90% training range or joint vehicle support for: " + ", ".join(reliability["outside_features"]) + ". Prediction reliability is reduced.")
                if reliability["nearest_joint_distance"] is not None:
                    st.caption(f"Nearest-neighbor distance {reliability['nearest_joint_distance']:.2f}; leave-nameplate-out 95th-percentile reference {reliability['joint_distance_limit']:.2f}.")
            else:
                st.caption("Input falls within synthetic demo training support; this does not guarantee accuracy for an individual vehicle." if demo_mode else "Input specifications fall within the observed training support; this does not guarantee accuracy for an individual vehicle.")
            estimates = predict_vehicle(results["models"], hp, torque_nm, weight_kg, drivetrain)
            calibrated = predict_with_conformal_interval(
                results["calibration_model"], row, results["calibration_residuals"], coverage
            )
            st.markdown("### Acceleration estimate")
            prod, interval = st.columns([1, 1.25], gap="large")
            with prod:
                with st.container(border=True):
                    st.markdown("#### Existing production Random Forest")
                    st.metric("Predicted 0–60 mph", f"{estimates['Random forest']:.2f} s")
                    st.caption("Demo model trained on generated examples; this estimate describes the synthetic generator only." if demo_mode else "Original model, trained on all 1,119 training records; holdout performance remains the reported production result.")
            with interval:
                with st.container(border=True):
                    st.markdown("#### Group-calibrated estimate")
                    st.metric("Separate calibration RF point", f"{calibrated['point_s']:.2f} s")
                    st.markdown(f"**{coverage:.0%} prediction interval:** {calibrated['lower_s']:.2f}–{calibrated['upper_s']:.2f} s")
                    st.caption("This interval is centered on its own separately fitted calibration RF, not the production RF. Nominal coverage is not guaranteed for an individual vehicle or subgroup.")
            st.markdown("### Vehicle specifications")
            specs = st.columns(6)
            for col, label, value in zip(specs,
                    ["Horsepower", "Torque", "Curb weight", "Drivetrain", "Power / weight", "Torque / weight"],
                    [f"{hp:,.0f} hp", f"{torque_lb_ft:,.0f} lb-ft", f"{weight_lb:,.0f} lb", drivetrain,
                     f"{row.iloc[0]['power_hp_per_1000kg']:.1f} hp / 1,000 kg", f"{row.iloc[0]['torque_nm_per_1000kg']:.1f} N·m / 1,000 kg"]):
                col.metric(label, value)
            st.markdown("### Model estimates")
            columns = st.columns(3)
            for col, name in zip(columns, ["Horsepower baseline", "Expanded linear regression", "Random forest"]):
                col.metric(name, f"{estimates[name]:.2f} s")
            st.caption("All point estimates are model outputs, not measured test results. Confidence and coverage vary by vehicle.")
            render_peer_benchmark(
                data, {"power_hp": hp, "torque_nm": torque_nm, "weight_kg": weight_kg,
                       "drivetrain": drivetrain}, estimates["Random forest"],
                key="predictor", label="Predicted time", demo_mode=demo_mode,
            )
            if st.checkbox("Explain production Random Forest estimate (SHAP)", key="predictor_shap"):
                show_shap(row, results, "production Random Forest estimate")
        except ValueError as exc:
            st.error(str(exc))
    st.markdown("### Synthetic training example ranges" if demo_mode else "### Training data ranges")
    ranges = pd.DataFrame([
        {"Measure": "Horsepower", "Minimum": f"{data['power_hp'].min():,.0f} hp", "Maximum": f"{data['power_hp'].max():,.0f} hp"},
        {"Measure": "Torque", "Minimum": f"{data['torque_nm'].min() / 1.3558179483:,.0f} lb-ft", "Maximum": f"{data['torque_nm'].max() / 1.3558179483:,.0f} lb-ft"},
        {"Measure": "Curb weight", "Minimum": f"{data['weight_kg'].min() / 0.45359237:,.0f} lb", "Maximum": f"{data['weight_kg'].max() / 0.45359237:,.0f} lb"},
    ])
    st.dataframe(ranges, use_container_width=True, hide_index=True)
    with st.expander("Full statistical summary (SI units)"):
        st.dataframe(data[["power_hp", "torque_nm", "weight_kg", TARGET]].describe().T, use_container_width=True)
