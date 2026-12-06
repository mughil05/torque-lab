"""Performance Tuner workspace renderer."""
from __future__ import annotations

from ..context import AnalysisBundle

import streamlit as st
from ..common import render_peer_benchmark, show_shap
from torquelab_ml import LB_TO_KG
from torquelab_ml import TARGET
from torquelab_ml import tune_vehicle
from torquelab_ml import LBFT_TO_NM


def _apply_scenario(horsepower: float, torque_lb_ft: float, weight_lb: float) -> None:
    scenario = st.session_state.get("tuner_scenario", "Custom")
    multipliers = {
        "Custom": (1.0, 1.0, 1.0),
        "Power +10%": (1.10, 1.0, 1.0),
        "Torque +10%": (1.0, 1.10, 1.0),
        "Weight −5%": (1.0, 1.0, .95),
        "Power +10% · weight −5%": (1.10, 1.0, .95),
    }
    hp_factor, torque_factor, weight_factor = multipliers[scenario]
    st.session_state["tuner_hp"] = min(2500, max(50, int(round(horsepower * hp_factor / 10) * 10)))
    st.session_state["tuner_torque"] = min(3000, max(1, int(round(torque_lb_ft * torque_factor / 10) * 10)))
    st.session_state["tuner_weight"] = min(10000, max(1000, int(round(weight_lb * weight_factor / 10) * 10)))


def render(analysis: AnalysisBundle) -> None:
    results = analysis
    data = analysis["data"]
    support = analysis["input_support"]
    demo_mode = analysis["demo_mode"]

    st.markdown("## Performance Tuner")
    st.markdown('<p class="section-note">Choose a generated example and explore bounded specification scenarios. Changes are model what-ifs; they are not validated modifications or guaranteed real-world gains.</p>' if demo_mode else '<p class="section-note">Choose a measured vehicle and explore bounded specification scenarios. Changes are model what-ifs; they are not validated modifications or guaranteed real-world gains.</p>', unsafe_allow_html=True)
    choices = data.sort_values(["manufacturer", "model", "year", "car_id"], kind="mergesort").copy()
    choices["vehicle_label"] = choices.apply(lambda row: f"{row['manufacturer']} {row['model']} · {row['year']} · {row['car_id']}", axis=1)
    selected_label = st.selectbox("Synthetic example" if demo_mode else "Real vehicle", choices["vehicle_label"].tolist(),
                                 index=choices["vehicle_label"].tolist().index(st.session_state["tuner_vehicle"]) if st.session_state.get("tuner_vehicle") in set(choices["vehicle_label"]) else 0,
                                 key="tuner_vehicle")
    vehicle = choices.loc[choices["vehicle_label"] == selected_label].iloc[0]
    original_weight_lb = float(vehicle["weight_kg"] / LB_TO_KG)
    values = st.columns(5)
    for col, label, value in zip(values,
        ["Horsepower", "Torque", "Curb weight", "Drivetrain", "Generated target 0–60" if demo_mode else "Measured 0–60"],
        [f"{vehicle['power_hp']:,.0f} hp", f"{vehicle['torque_nm'] / 1.3558179483:,.0f} lb-ft",
         f"{original_weight_lb:,.0f} lb", vehicle["drivetrain"], f"{vehicle[TARGET]:.2f} s"]):
        col.metric(label, value)
    original_torque_lb_ft = float(vehicle["torque_nm"] / LBFT_TO_NM)
    st.selectbox("Scenario preset", ["Custom", "Power +10%", "Torque +10%", "Weight −5%", "Power +10% · weight −5%"],
        key="tuner_scenario", on_change=_apply_scenario,
        args=(float(vehicle["power_hp"]), original_torque_lb_ft, original_weight_lb))
    if st.session_state.get("tuner_active_car_id") != str(vehicle["car_id"]):
        st.session_state["tuner_active_car_id"] = str(vehicle["car_id"])
        st.session_state["tuner_hp"] = min(2500, max(50, int(round(vehicle["power_hp"] / 10) * 10)))
        st.session_state["tuner_torque"] = min(3000, max(1, int(round(original_torque_lb_ft / 10) * 10)))
        st.session_state["tuner_weight"] = min(10000, max(1000, int(round(original_weight_lb / 10) * 10)))
    tune_controls = st.columns(3)
    adjusted_hp = tune_controls[0].slider("Hypothetical horsepower (hp)", 50, 2500, step=10, key="tuner_hp")
    adjusted_torque_lb_ft = tune_controls[1].slider("Hypothetical torque (lb-ft)", 1, 3000, step=10, key="tuner_torque")
    adjusted_weight_lb = tune_controls[2].slider("Hypothetical curb weight (lb)", 1000, 10000, step=50, key="tuner_weight")
    st.caption("Input bounds match TorqueLab's broad plausibility rules. They are not engineering or component safety limits.")
    try:
        tuned = tune_vehicle(results["models"], support, vehicle, adjusted_hp, adjusted_weight_lb,
                             torque_nm=adjusted_torque_lb_ft * LBFT_TO_NM)
        left_card, right_card = st.columns(2, gap="large")
        with left_card:
            with st.container(border=True):
                st.markdown("### Original vehicle")
                st.metric("Random Forest prediction", f"{tuned['original_prediction_s']:.2f} s")
                st.write(f"{vehicle['power_hp']:.0f} hp · {vehicle['torque_nm'] / 1.3558179483:.0f} lb-ft · {original_weight_lb:.0f} lb · {vehicle['drivetrain']}")
                st.metric("Power-to-weight", f"{tuned['original_power_hp_per_1000kg']:.1f} hp / 1,000 kg")
        with right_card:
            with st.container(border=True):
                st.markdown("### Modified specifications")
                st.metric("Random Forest prediction", f"{tuned['modified_prediction_s']:.2f} s",
                          delta=f"{tuned['change_s']:+.2f} s vs original", delta_color="inverse")
                st.write(f"{adjusted_hp:.0f} hp · {adjusted_torque_lb_ft:.0f} lb-ft · {adjusted_weight_lb:.0f} lb · {vehicle['drivetrain']}")
                ratio_change = tuned["modified_power_hp_per_1000kg"] - tuned["original_power_hp_per_1000kg"]
                st.metric("Power-to-weight", f"{tuned['modified_power_hp_per_1000kg']:.1f} hp / 1,000 kg", delta=f"{ratio_change:+.1f} hp / 1,000 kg")
        st.caption("Negative predicted time change indicates a shorter model estimate; positive indicates a regression. This is not a causal mechanical simulation.")
        if st.checkbox("Explain modified estimate (SHAP)", key="tuner_shap"):
            show_shap(tuned["modified_row"], results, "modified Random Forest estimate")
        if tuned["reliability"]["is_out_of_distribution"]:
            st.warning("Reliability warning: modified specifications are outside training support for: " + ", ".join(tuned["outside_features"]) + ". Prediction reliability is reduced.")
        render_peer_benchmark(data, tuned["modified_row"].iloc[0], tuned["modified_prediction_s"],
                              key="tuner", label="Hypothetical prediction", demo_mode=demo_mode)
    except ValueError as exc:
        st.error(str(exc))
    st.info("These are hypothetical model estimates based on changed input specifications. They are not validated mechanical modifications and do not account for safety, drivability, emissions, or component limits.")
