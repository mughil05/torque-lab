"""Observed-performance leaderboards with explicit vehicle segments."""
from __future__ import annotations

import altair as alt
import streamlit as st

from ..context import AnalysisBundle
from torquelab_ml import LB_TO_KG, TARGET, leaderboard


def render(analysis: AnalysisBundle) -> None:
    data = analysis["data"]
    demo_mode = analysis["demo_mode"]
    st.markdown("## Performance leaderboards")
    st.caption("Rankings use generated synthetic targets and specifications." if demo_mode else "Rankings use observed source records, never model predictions. Filters expose comparable horsepower and drivetrain segments.")
    fastest_label = "Fastest generated 0–60 mph" if demo_mode else "Fastest measured 0–60 mph"
    ranking = st.selectbox("Ranking", [fastest_label, "Highest horsepower", "Best horsepower-to-weight"])
    filters = st.columns(4)
    make = filters[0].selectbox("Manufacturer", ["All manufacturers"] + sorted(data.manufacturer.unique().tolist()))
    drive = filters[1].selectbox("Drivetrain", ["All drivetrains"] + sorted(data.drivetrain.unique().tolist()))
    power_band = filters[2].selectbox("Power segment", ["All power levels", "≤150 hp", "151–250 hp", "251–400 hp", ">400 hp"])
    top_n = filters[3].selectbox("Rows", [10, 25, 50, 100], index=1)
    ranking_key = "Fastest measured 0–60 mph" if demo_mode and ranking == fastest_label else ranking
    ranked = leaderboard(data, ranking_key, make, drive)
    ranges = {"≤150 hp": (float("-inf"), 150), "151–250 hp": (150, 250),
              "251–400 hp": (250, 400), ">400 hp": (400, float("inf"))}
    if power_band != "All power levels":
        low, high = ranges[power_band]
        ranked = ranked[ranked.power_hp.gt(low) & ranked.power_hp.le(high)]
    if ranked.empty:
        st.warning("No records match the selected segment.")
        return
    ranked = ranked.head(top_n).copy()
    ranked["Torque (lb-ft)"] = ranked.torque_nm / 1.3558179483
    ranked["Curb weight (lb)"] = ranked.weight_kg / LB_TO_KG
    ranked["Power-to-weight (hp / 1,000 kg)"] = ranked.power_hp / (ranked.weight_kg / 1000)
    ranked["Vehicle"] = ranked.apply(lambda row: f"{row.manufacturer} {row.model} · {row.year}", axis=1)
    if ranking == fastest_label:
        x_field, x_title = TARGET, "Generated target 0–60 mph (s) · lower is faster" if demo_mode else "Measured 0–60 mph (s) · lower is faster"
    elif ranking == "Highest horsepower":
        x_field, x_title = "power_hp", "Published horsepower (hp)"
    else:
        x_field, x_title = "Power-to-weight (hp / 1,000 kg)", "Power-to-weight (hp / 1,000 kg)"
    chart = alt.Chart(ranked).mark_bar(cornerRadiusEnd=4, color="#d9a65c").encode(
        x=alt.X(f"{x_field}:Q", title=x_title),
        y=alt.Y("Vehicle:N", sort=ranked["Vehicle"].tolist(), title=None, axis=alt.Axis(labelLimit=330)),
        tooltip=["Vehicle:N", "Drivetrain:N", alt.Tooltip("power_hp:Q", title="Horsepower", format=".0f"),
                 alt.Tooltip(f"{TARGET}:Q", title="Generated target (s)" if demo_mode else "Observed 0–60 (s)", format=".2f"),
                 alt.Tooltip("Power-to-weight (hp / 1,000 kg):Q", format=".1f")],
    ).properties(height=max(260, 32 * len(ranked)))
    st.altair_chart(chart, use_container_width=True)
    display = ranked.rename(columns={"manufacturer": "Manufacturer", "model": "Model", "year": "Year",
        "drivetrain": "Drivetrain", "power_hp": "Horsepower (hp)", TARGET: "Generated target 0–60 (s)" if demo_mode else "Measured 0–60 (s)"})
    st.dataframe(display[["Manufacturer", "Model", "Year", "Drivetrain", "Horsepower (hp)",
        "Torque (lb-ft)", "Curb weight (lb)", "Power-to-weight (hp / 1,000 kg)", "Generated target 0–60 (s)" if demo_mode else "Measured 0–60 (s)"]].round(1),
        use_container_width=True, hide_index=True)
    st.caption(f"Showing {len(ranked)} distinct manufacturer/model/year examples · {ranking.lower()}." if demo_mode else f"Showing {len(ranked)} distinct manufacturer/model/year records · {ranking.lower()}.")
