"""Interactive, source-aware vehicle exploration and performance segments."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from ..context import AnalysisBundle
from torquelab_ml import TARGET


def render(analysis: AnalysisBundle) -> None:
    data = analysis["data"].copy()
    demo_mode = analysis["demo_mode"]
    st.markdown("## Vehicle explorer")
    st.markdown('<p class="section-note">Filter generated fictional examples and explore synthetic power-to-weight relationships. Targets follow the deterministic demo formula; they are not observed performance.</p>' if demo_mode else '<p class="section-note">Filter the source-verified cohort, inspect measured performance distributions, and explore power-to-weight relationships. All acceleration values in this workspace are observed source tests.</p>', unsafe_allow_html=True)
    filters = st.columns(3)
    makes = filters[0].multiselect("Manufacturers", sorted(data.manufacturer.unique()), placeholder="All manufacturers")
    drives = filters[1].multiselect("Drivetrains", sorted(data.drivetrain.unique()), default=sorted(data.drivetrain.unique()))
    hp_low, hp_high = filters[2].slider("Horsepower range", float(data.power_hp.min()), float(data.power_hp.max()),
                                       (float(data.power_hp.min()), float(data.power_hp.max())), step=10.0)
    time_low, time_high = st.slider("Generated target range (seconds)" if demo_mode else "Measured 0–60 range (seconds)", float(data[TARGET].min()), float(data[TARGET].max()),
                                    (float(data[TARGET].min()), float(data[TARGET].max())), step=.1)
    filtered = data
    if makes:
        filtered = filtered[filtered.manufacturer.isin(makes)]
    if drives:
        filtered = filtered[filtered.drivetrain.isin(drives)]
    filtered = filtered[filtered.power_hp.between(hp_low, hp_high) & filtered[TARGET].between(time_low, time_high)]
    if filtered.empty:
        st.warning("No examples match these filters. Widen a range to continue." if demo_mode else "No source records match these filters. Widen a range to continue.")
        return
    st.caption(f"{len(filtered):,} generated examples · {filtered.group_key.nunique():,} synthetic groups · target median {filtered[TARGET].median():.2f} s" if demo_mode else f"{len(filtered):,} records · {filtered.group_key.nunique():,} nameplate groups · measured time median {filtered[TARGET].median():.2f} s")

    map_tab, distribution_tab, records_tab = st.tabs(["Performance map", "Distributions & segments", "Generated examples" if demo_mode else "Source records"])
    with map_tab:
        st.markdown("### Power-to-weight vs generated target" if demo_mode else "### Power-to-weight vs measured acceleration")
        scatter = alt.Chart(filtered).mark_circle(size=72, opacity=.72).encode(
            x=alt.X("power_hp_per_1000kg:Q", title="Power-to-weight (hp / 1,000 kg)"),
            y=alt.Y(f"{TARGET}:Q", title="Generated target (s)" if demo_mode else "Measured 0–60 mph (s)"),
            color=alt.Color("drivetrain:N", scale=alt.Scale(range=["#d9a65c", "#6bb7b0", "#8fa9c5", "#c66c61"])),
            tooltip=["manufacturer:N", "model:N", "year:N", "drivetrain:N",
                     alt.Tooltip("power_hp_per_1000kg:Q", format=".1f"), alt.Tooltip(f"{TARGET}:Q", format=".2f")],
        ).properties(height=390)
        st.altair_chart(scatter, use_container_width=True)
        st.caption("Generated associations are descriptive and do not establish mechanical causal effects." if demo_mode else "Observed associations are descriptive. Engineered ratios overlap with their source specifications and do not establish causal effects.")
    with distribution_tab:
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### Measured acceleration distribution")
            hist = alt.Chart(filtered).mark_bar(color="#d9a65c", cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X(f"{TARGET}:Q", bin=alt.Bin(maxbins=24), title="Measured 0–60 mph (s)"),
                y=alt.Y("count():Q", title="Vehicle records"),
                tooltip=[alt.Tooltip("count():Q", title="Records")],
            ).properties(height=280)
            st.altair_chart(hist, use_container_width=True)
        with right:
            st.markdown("#### Numeric correlation")
            columns = ["power_hp", "torque_nm", "weight_kg", "power_hp_per_1000kg", "torque_nm_per_1000kg", TARGET]
            matrix = filtered[columns].corr().rename(columns={TARGET: "0–60 (s)"}, index={TARGET: "0–60 (s)"})
            st.dataframe(matrix.round(2), use_container_width=True)
            st.caption("Pearson correlation is unadjusted and descriptive; correlated inputs are not independent effects.")
        st.markdown("#### Vehicle segments")
        segments = filtered.assign(power_segment=pd.cut(
            filtered.power_hp, [-float("inf"), 150, 250, 400, float("inf")],
            labels=["≤150 hp", "151–250 hp", "251–400 hp", ">400 hp"],
        )).groupby(["power_segment", "drivetrain"], observed=True).agg(
            Vehicles=("car_id", "size"), Median_measured_s=(TARGET, "median")).reset_index()
        segment_chart = alt.Chart(segments).mark_bar(cornerRadiusEnd=3).encode(
            x=alt.X("Vehicles:Q", title="Generated examples" if demo_mode else "Source records"),
            y=alt.Y("power_segment:N", title="Horsepower segment"),
            color=alt.Color("drivetrain:N"),
            tooltip=["power_segment:N", "drivetrain:N", "Vehicles:Q", alt.Tooltip("Median_measured_s:Q", format=".2f")],
        ).properties(height=250)
        st.altair_chart(segment_chart, use_container_width=True)
        st.dataframe(segments, use_container_width=True, hide_index=True)
    with records_tab:
        columns = ["manufacturer", "model", "trim", "year", "power_hp", "torque_nm", "weight_kg", "drivetrain", TARGET]
        st.dataframe(filtered[columns].sort_values([TARGET, "manufacturer", "model"], kind="mergesort"),
                     use_container_width=True, hide_index=True)
