"""TorqueLab Streamlit shell: setup, navigation, loading, and workspace dispatch."""
from __future__ import annotations

from collections.abc import Callable
from typing import cast

import streamlit as st

from torquelab_ml.config import ARTIFACTS, DATABASE
from torquelab_ui.common import apply_theme
from torquelab_ui.context import AnalysisBundle
from torquelab_ui.loader import ArtifactLoadError, load_analysis
from torquelab_ml.synthetic_demo import build_synthetic_demo
from torquelab_ui.workspaces import (
    compare,
    diagnostics,
    explore,
    home,
    leaderboards,
    method_data,
    predictor,
    tuner,
)

st.set_page_config(
    page_title="TorqueLab | Performance Analytics",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="auto",
)
apply_theme()


@st.cache_resource(show_spinner="Preparing TorqueLab analysis…")
def cached_analysis(demo_mode: bool = False) -> AnalysisBundle:
    if demo_mode:
        return cast(AnalysisBundle, build_synthetic_demo())
    return load_analysis()


WORKSPACES: dict[str, Callable[[AnalysisBundle], None]] = {
    "Home": home.render,
    "Performance Predictor": predictor.render,
    "Performance Tuner": tuner.render,
    "Explore Data": explore.render,
    "Compare Cars": compare.render,
    "Leaderboards": leaderboards.render,
    "Model Evaluation & Diagnostics": diagnostics.render,
    "Method & Data": method_data.render,
}


with st.sidebar:
    st.markdown('<div class="eyebrow">TORQUELAB / ANALYTICS</div>', unsafe_allow_html=True)
    st.markdown("### Control room")
    default_data_mode = 0
    data_mode = st.radio(
        "Data mode",
        ["Synthetic demo", "Authorized local dataset"],
        index=default_data_mode,
        key="data_mode",
    )
    demo_mode = data_mode == "Synthetic demo"
    view = st.radio(
        "Workspace",
        list(WORKSPACES),
        label_visibility="collapsed",
        key="workspace",
    )
    st.divider()
    st.caption("Target")
    st.markdown("**0–60 mph · seconds**")
    st.caption("Generated fictional examples" if demo_mode else "Gasoline only · Car and Driver source only")
    if not demo_mode and st.button("Rebuild analysis", use_container_width=True):
        cached_analysis.clear()
        st.rerun()
    if demo_mode:
        st.caption("Seeded fictional records · no upstream data or saved artifacts")
    else:
        st.caption("Fixed seed · grouped holdout · no imputation")
        st.caption("Saved models are reused; grouped cross-validation is written separately.")

if not demo_mode and not DATABASE.exists():
    st.error("No authorized local source database is available.")
    st.code(".venv/bin/python verify_reproducibility.py --source-dir /path/to/authorized/checkout --database /path/to/car-performance-data.db")
    st.info("Use Synthetic demo to explore the interface, or provide a source copy you are authorized to use.")
    st.stop()

if not demo_mode and not (ARTIFACTS / "models.joblib").exists():
    st.info("Saved model artifacts are missing. TorqueLab will regenerate them from the local source database.")

try:
    results = cached_analysis(demo_mode)
except ArtifactLoadError as exc:
    st.error("TorqueLab could not load a compatible analysis bundle.")
    st.write(str(exc))
    st.markdown(
        "Activate the project environment, verify the pinned source database, regenerate artifacts, "
        "then start Streamlit from that same environment."
    )
    st.code("source .venv/bin/activate\npython verify_reproducibility.py\npython torquelab.py\nstreamlit run app.py")
    st.stop()

if demo_mode:
    st.info("Synthetic demo mode · all records and targets are generated examples, not real vehicles or observed tests. Metrics shown here do not describe TorqueLab's source-data evaluation.")

if view != "Home":
    st.markdown('<div class="eyebrow">VEHICLE PERFORMANCE / 0–60 MPH</div>', unsafe_allow_html=True)
    st.title("TorqueLab")

WORKSPACES[view](results)

st.divider()
st.caption(
    "TorqueLab · Car Performance Analytics  |  "
    + (f"Synthetic demo fingerprint: `{results['manifest']['dataset_sha256'][:16]}`"
       if demo_mode else f"Source database fingerprint: `{results['manifest']['dataset_sha256'][:16]}`")
    + "  |  Generated artifacts are local and ignored by Git."
)
