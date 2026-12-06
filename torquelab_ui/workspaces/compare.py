"""Compare Cars workspace renderer."""
from __future__ import annotations

from ..context import AnalysisBundle

import streamlit as st
from ..common import show_shap
from ..common import render_peer_benchmark
from torquelab_ml import LB_TO_KG
from torquelab_ml import TARGET
from torquelab_ml import prediction_frame
import pandas as pd
import altair as alt


def render(analysis: AnalysisBundle) -> None:
    results = analysis
    data = analysis["data"]
    demo_mode = analysis["demo_mode"]

    st.markdown("## Compare Cars")
    st.caption("Select generated fictional examples for a side-by-side comparison." if demo_mode else "Select source-verified records from the cleaned cohort for a side-by-side comparison.")
    ordered = data.sort_values(["manufacturer", "model", "year", "car_id"], kind="mergesort").copy()
    ordered["vehicle_label"] = ordered.apply(lambda row: f"{row['manufacturer']} {row['model']} · {row['year']} · {row['car_id']}", axis=1)
    labels = ordered["vehicle_label"].tolist()
    select_a, select_b = st.columns(2)
    label_a = select_a.selectbox("Vehicle A", labels, index=0, key="compare_vehicle_one")
    initial_b = 1 if len(labels) > 1 else 0
    label_b = select_b.selectbox("Vehicle B", labels, index=initial_b, key="compare_vehicle_two")
    car_a = ordered.loc[ordered["vehicle_label"] == label_a].iloc[0]
    car_b = ordered.loc[ordered["vehicle_label"] == label_b].iloc[0]

    def render_compare_card(car, label):
        with st.container(border=True):
            st.markdown(f"### {car['manufacturer']} {car['model']}")
            st.caption(f"{car['year']} · {car['trim'] if pd.notna(car['trim']) else 'Trim not recorded'} · {car['drivetrain']}")
            row = prediction_frame(car["power_hp"], car["torque_nm"], car["weight_kg"], car["drivetrain"])
            prediction = float(results["models"]["Random forest"].predict(row[[
                "power_hp", "torque_nm", "weight_kg", "power_hp_per_1000kg",
                "torque_nm_per_1000kg", "drivetrain",
            ]])[0])
            cells = st.columns(2)
            cells[0].metric("Horsepower", f"{car['power_hp']:.0f} hp")
            cells[1].metric("Torque", f"{car['torque_nm'] / 1.3558179483:.0f} lb-ft")
            cells[0].metric("Curb weight", f"{car['weight_kg'] / LB_TO_KG:.0f} lb")
            cells[1].metric("Drivetrain", car["drivetrain"])
            cells[0].metric("Power-to-weight", f"{row.iloc[0]['power_hp_per_1000kg']:.1f} hp / 1,000 kg")
            cells[1].metric("Generated target 0–60" if demo_mode else "Measured 0–60", f"{car[TARGET]:.2f} s")
            st.metric("Existing RF prediction", f"{prediction:.2f} s")
        if st.checkbox(f"Explain {label} prediction (SHAP)", key=f"compare_shap_{label}"):
            show_shap(row, results, f"{label} vehicle")
        return prediction, float(row.iloc[0]["power_hp_per_1000kg"])

    card_a, card_b = st.columns(2, gap="large")
    with card_a:
        pred_a, ratio_a = render_compare_card(car_a, "Vehicle A")
    with card_b:
        pred_b, ratio_b = render_compare_card(car_b, "Vehicle B")
    st.markdown("### Comparison")
    if demo_mode:
        st.write("These generated examples follow the synthetic target formula; the difference is not an observed vehicle comparison.")
    elif car_a[TARGET] < car_b[TARGET]:
        st.write(f"**{car_a['model']}** has the faster measured 0–60 time by {car_b[TARGET] - car_a[TARGET]:.2f} s.")
    elif car_b[TARGET] < car_a[TARGET]:
        st.write(f"**{car_b['model']}** has the faster measured 0–60 time by {car_a[TARGET] - car_b[TARGET]:.2f} s.")
    else:
        st.write("Both records have the same measured 0–60 time.")
    if ratio_a != ratio_b:
        better = "Vehicle A" if ratio_a > ratio_b else "Vehicle B"
        st.write(f"{better} has the higher horsepower-to-weight ratio ({max(ratio_a, ratio_b):.1f} hp / 1,000 kg).")
    difference = st.columns(3)
    difference[0].metric("Horsepower · B − A", f"{car_b['power_hp'] - car_a['power_hp']:+.0f} hp")
    difference[1].metric("Torque · B − A", f"{(car_b['torque_nm'] - car_a['torque_nm']) / 1.3558179483:+.0f} lb-ft")
    difference[2].metric("Weight · B − A", f"{(car_b['weight_kg'] - car_a['weight_kg']) / LB_TO_KG:+.0f} lb")
    st.caption(f"Random Forest estimates: Vehicle A {pred_a:.2f} s · Vehicle B {pred_b:.2f} s. These are model predictions, not measurements.")
    st.markdown("### Generated targets and model predictions" if demo_mode else "### Observed and predicted performance")
    target_label = "Generated target" if demo_mode else "Observed test"
    comparison = pd.DataFrame([
        {"Vehicle": "Vehicle A", "Measure": target_label, "0–60 time (s)": float(car_a[TARGET])},
        {"Vehicle": "Vehicle A", "Measure": "RF estimate", "0–60 time (s)": pred_a},
        {"Vehicle": "Vehicle B", "Measure": target_label, "0–60 time (s)": float(car_b[TARGET])},
        {"Vehicle": "Vehicle B", "Measure": "RF estimate", "0–60 time (s)": pred_b},
    ])
    chart = alt.Chart(comparison).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("0–60 time (s):Q", title="Acceleration time (seconds)"),
        y=alt.Y("Vehicle:N", title=None),
        yOffset="Measure:N",
        color=alt.Color("Measure:N", scale=alt.Scale(domain=[target_label, "RF estimate"], range=["#d9a65c", "#6bb7b0"])),
        tooltip=["Vehicle:N", "Measure:N", alt.Tooltip("0–60 time (s):Q", format=".2f")],
    ).properties(height=150)
    st.altair_chart(chart, use_container_width=True)
    with st.expander("Benchmark Vehicle A against nearest peers"):
        render_peer_benchmark(data, car_a, float(car_a[TARGET]), key="compare_a", label="Vehicle A target", demo_mode=demo_mode)
    with st.expander("Benchmark Vehicle B against nearest peers"):
        render_peer_benchmark(data, car_b, float(car_b[TARGET]), key="compare_b", label="Vehicle B target", demo_mode=demo_mode)
