"""Shared Streamlit styles, navigation, and optional explanation rendering."""
from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from torquelab_ml import create_shap_explainer, safe_explain_rf_prediction
from torquelab_ml import comparable_vehicles, peer_performance_summary
from torquelab_ml import TARGET
from .context import AnalysisBundle


def apply_theme() -> None:
    """Apply the shared graphite, titanium, and amber automotive design system."""
    alt.themes.register("torquelab", lambda: {"config": {
        "background": "#0a0d11",
        "view": {"stroke": "transparent"},
        "axis": {"labelColor": "#b6c0cc", "titleColor": "#e7ebf0", "gridColor": "#27303a", "domainColor": "#4b5663"},
        "legend": {"labelColor": "#c7ced7", "titleColor": "#e7ebf0"},
        "title": {"color": "#f0f3f6"},
        "range": {"category": ["#d9a65c", "#6bb7b0", "#8fa9c5", "#c66c61", "#a78ac5"]},
    }})
    alt.themes.enable("torquelab")
    st.markdown("""
<style>
  :root { color-scheme:dark; --ink:#f0f3f6; --muted:#a5b0bd; --panel:#12171d; --panel-raised:#171e26; --line:#2b3540; --accent:#d9a65c; --signal:#cf695d; --good:#6bb7a6; }
  html, body, [class*="css"] { font-family:-apple-system,BlinkMacSystemFont,'Avenir Next','Segoe UI',sans-serif; }
  .stApp { background:radial-gradient(ellipse at 48% -12%,#1a2430 0%,#0a0d11 42%); color:var(--ink); }
  [data-testid="stSidebar"] { background:#0d1218; border-right:1px solid var(--line); }
  [data-testid="stSidebar"] > div:first-child { padding-top:1.2rem; }
  .block-container { max-width:1560px; padding:1.7rem 2.2rem 3.6rem; }
  h1,h2,h3 { letter-spacing:-.035em; }
  h1 { font-weight:780 !important; }
  h2 { margin-top:1.5rem !important; font-weight:680 !important; }
  h3 { font-weight:640 !important; }
  .eyebrow { color:var(--accent); font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.7rem; letter-spacing:.16em; text-transform:uppercase; font-weight:700; }
  .hero { border:1px solid #34404c; border-left:4px solid var(--accent); background:linear-gradient(115deg,rgba(25,34,44,.98),rgba(17,22,29,.94)); border-radius:16px; padding:clamp(1.2rem,3vw,2.2rem); margin:.6rem 0 1.4rem; box-shadow:0 18px 40px rgba(0,0,0,.18); }
  .hero p { color:var(--muted); margin:.5rem 0 0; max-width:820px; line-height:1.65; }
  .metric-card { border:1px solid var(--line); background:linear-gradient(145deg,#171e26,#11161c); border-radius:14px; padding:1.05rem 1.15rem; min-height:118px; box-shadow:0 10px 24px rgba(0,0,0,.12); }
  .metric-label { color:var(--muted); font-size:.72rem; text-transform:uppercase; letter-spacing:.095em; }
  .metric-value { color:var(--ink); font-size:1.7rem; font-weight:760; margin-top:.32rem; font-variant-numeric:tabular-nums; }
  .metric-caption { color:#8d9aaa; font-size:.76rem; margin-top:.3rem; line-height:1.45; }
  .metric-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:.85rem; margin:.5rem 0 1.5rem; }
  .metric-card { min-width:0; overflow-wrap:anywhere; }
  @media (max-width: 980px) { .block-container { padding-left:1.2rem; padding-right:1.2rem; } .metric-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
  @media (max-width: 560px) { .block-container { padding:.8rem .75rem 2rem; } .metric-grid { gap:.55rem; } .metric-card { padding:.78rem; min-height:98px; } .metric-value { font-size:1.28rem; } .metric-label,.metric-caption { font-size:.67rem; } h1 { font-size:2rem !important; } }
  .section-note { color:var(--muted); font-size:.94rem; line-height:1.6; }
  div[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); padding:.95rem 1.05rem; border-radius:13px; }
  div[data-testid="stMetricLabel"] { color:var(--muted); }
  div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
  div[data-testid="stExpander"] { border-color:var(--line); border-radius:12px; background:rgba(18,23,29,.55); }
  [data-testid="stTabs"] button { min-height:44px; font-weight:650; }
  [data-testid="stSidebar"] [data-testid="stRadio"] label { min-height:42px; padding:.5rem .65rem; border-radius:8px; }
  [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) { background:#202832; color:var(--accent); }
  .stButton>button, .stFormSubmitButton>button { min-height:44px; border-radius:10px; border:1px solid #705a3a; background:linear-gradient(145deg,#473823,#30281d); color:#f8f3e9; font-weight:700; transition:all .16s ease; }
  .stButton>button:hover, .stFormSubmitButton>button:hover { border-color:var(--accent); color:#ffe1a8; transform:translateY(-1px); }
  input, textarea, [data-baseweb="select"] > div { border-radius:9px !important; }
  :focus-visible { outline:2px solid var(--accent) !important; outline-offset:2px !important; }
  [data-testid="stAlert"] { border-radius:12px; }
  hr { border-color:var(--line); }
</style>
""", unsafe_allow_html=True)

def cached_shap_explainer(model_key: str, background_key: str, _model, _background):
    return create_shap_explainer(_model, _background)

def shap_chart(explanation: dict[str, object], label: str) -> None:
    """Render compact signed SHAP contributions, with time units and baseline."""
    st.markdown(f"#### Why the model estimated {label}")
    st.caption(f"Baseline {explanation['baseline_s']:.2f} s → prediction {explanation['prediction_s']:.2f} s. Contributions are seconds; positive pushes slower and negative pushes faster.")
    st.markdown('<p class="section-note">Each bar shows how one vehicle feature shifts the estimate from the baseline: positive contributions increase predicted 0–60 time, while negative contributions decrease it.</p>', unsafe_allow_html=True)
    def readable_feature(name: str) -> str:
        labels = {
            "power_hp_per_1000kg": "Power-to-weight ratio",
            "torque_nm_per_1000kg": "Torque-to-weight ratio",
            "power_hp": "Horsepower",
            "torque_nm": "Torque",
            "weight_kg": "Curb weight",
        }
        if name.startswith("Drivetrain "):
            return name
        return labels.get(name, name.replace("_", " ").title())
    chart_data = pd.DataFrame({
        "Feature": [readable_feature(name) for name in explanation["feature_names"]],
        "Contribution (s)": explanation["contributions_s"],
    }).assign(_magnitude=lambda frame: frame["Contribution (s)"].abs())
    chart_data = chart_data.sort_values("_magnitude", ascending=False, kind="mergesort").reset_index(drop=True)
    current = explanation["baseline_s"]
    starts, ends = [], []
    for value in chart_data["Contribution (s)"]:
        starts.append(current)
        current += value
        ends.append(current)
    chart_data["Start (s)"], chart_data["End (s)"] = starts, ends
    chart_data["Order"] = range(len(chart_data))
    chart_data["Effect"] = chart_data["Contribution (s)"].map(lambda value: "Slower" if value > 0 else "Faster")
    chart = alt.Chart(chart_data).mark_bar(cornerRadiusEnd=3, height=16).encode(
        x=alt.X("Start (s):Q", title="Cumulative model output (s)", scale=alt.Scale(zero=False)),
        x2=alt.X2("End (s):Q"),
        y=alt.Y("Feature:N", sort=chart_data["Feature"].tolist(), title=None,
                axis=alt.Axis(labelLimit=220, labelFontSize=11, labelPadding=8)),
        color=alt.Color("Effect:N", scale=alt.Scale(domain=["Faster", "Slower"], range=["#53b7a5", "#e34242"]), legend=None),
        tooltip=["Feature:N", alt.Tooltip("Contribution (s):Q", format="+.3f"),
                 alt.Tooltip("Start (s):Q", format=".3f"), alt.Tooltip("End (s):Q", format=".3f"), "Effect:N"],
    ).properties(height=max(260, 42 * len(chart_data)))
    references = pd.DataFrame({
        "value": [explanation["baseline_s"], explanation["prediction_s"]],
        "label": ["Background baseline", "Model prediction"],
    })
    rules = alt.Chart(references).mark_rule(strokeDash=[4, 3]).encode(
        x=alt.X("value:Q"), color=alt.Color("label:N", scale=alt.Scale(range=["#aab2bd", "#e34242"]), title=None),
        tooltip=["label:N", alt.Tooltip("value:Q", format=".3f")],
    )
    st.altair_chart((chart + rules).properties(height=max(300, 42 * len(chart_data))), use_container_width=True)
    st.caption("SHAP describes model behavior, not physical causation. Correlated specifications and engineered ratios can make individual attributions sensitive to background assumptions.")

def show_shap(row: pd.DataFrame, results: AnalysisBundle, context: str) -> None:
    """Show cached TreeSHAP output when available without blocking predictions."""
    try:
        explainer = cached_shap_explainer(
            results["shap_model_key"], results["shap_background_key"],
            results["models"]["Random forest"], results["shap_background"],
        )
        explanation, error = safe_explain_rf_prediction(
            results["models"]["Random forest"], row, results["shap_background"], explainer
        )
        if error:
            st.warning(f"SHAP explanation is unavailable for this input ({error}). Prediction output remains valid.")
        else:
            shap_chart(explanation, context)
    except Exception as exc:
        st.warning(f"SHAP explanation is unavailable for this input ({type(exc).__name__}). Prediction output remains valid.")


def render_peer_benchmark(data: pd.DataFrame, query: pd.Series | dict[str, object],
                          reference_seconds: float, *, key: str, label: str,
                          demo_mode: bool = False) -> None:
    """Show a deterministic nearest-peer benchmark with observed/predicted labels."""
    peers = comparable_vehicles(
        data, query, limit=8, exclude_car_id=str(query.get("car_id", "")) or None
    )
    if peers.empty:
        st.info("No comparable records are available for this vehicle.")
        return
    summary = peer_performance_summary(peers, reference_seconds)
    st.markdown(f"#### {label} vs nearest peers")
    st.caption("Peers use deterministic IQR-scaled similarity. Their values are generated targets, not observations." if demo_mode else "Peers are selected by IQR-scaled horsepower, torque, curb weight, plus a drivetrain mismatch penalty. Peer times are observed tests; the reference is a model estimate or selected vehicle's measured time.")
    metrics = st.columns(3)
    metrics[0].metric("Generated peer median" if demo_mode else "Observed peer median", f"{summary['observed_peer_median_s']:.2f} s")
    metrics[1].metric("Slower peer fraction", f"{summary['faster_than_peer_fraction']:.0%}", help="Share of selected peer targets slower than the reference." if demo_mode else "Fraction of these eight peer observations that are slower than the reference time.")
    metrics[2].metric("Comparable records", str(summary["peer_count"]))
    peer_frame = peers[["manufacturer", "model", "year", "power_hp", "drivetrain", "similarity_distance", TARGET]].copy()
    peer_frame["vehicle"] = peer_frame.apply(lambda row: f"{row.manufacturer} {row.model} · {row.year}", axis=1)
    chart = alt.Chart(peer_frame).mark_bar(cornerRadiusEnd=4, color="#6bb7b0").encode(
        x=alt.X(f"{TARGET}:Q", title="Generated peer target (s)" if demo_mode else "Observed peer 0–60 time (s)"),
        y=alt.Y("vehicle:N", sort="-x", title=None, axis=alt.Axis(labelLimit=250)),
        tooltip=["manufacturer:N", "model:N", "year:N", alt.Tooltip(f"{TARGET}:Q", title="Generated target (s)" if demo_mode else "Observed time (s)", format=".2f"),
                 alt.Tooltip("similarity_distance:Q", format=".2f")],
    ).properties(height=235)
    st.altair_chart(chart, use_container_width=True, key=f"peer_chart_{key}")

def navigate_to(destination: str, tuner_label: str | None = None,
                compare_labels: tuple[str, str] | None = None) -> None:
    """Update workspace state in a button callback before widgets are created."""
    if tuner_label is not None:
        st.session_state["tuner_vehicle"] = tuner_label
    if compare_labels is not None:
        st.session_state["compare_vehicle_one"], st.session_state["compare_vehicle_two"] = compare_labels
    st.session_state["workspace"] = destination

cached_shap_explainer = st.cache_resource(cached_shap_explainer)
