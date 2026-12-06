"""The clean-checkout demo renders each workspace without local source files."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_synthetic_demo_renders_all_workspaces_and_ood_warning() -> None:
    root = Path(__file__).resolve().parents[2]
    app = AppTest.from_file(str(root / "app.py"), default_timeout=90).run()
    assert not app.exception
    assert next(radio for radio in app.radio if radio.label == "Data mode").value == "Synthetic demo"

    workspaces = [
        "Home", "Performance Predictor", "Performance Tuner", "Explore Data",
        "Compare Cars", "Leaderboards", "Model Evaluation & Diagnostics", "Method & Data",
    ]
    for workspace in workspaces:
        next(radio for radio in app.radio if radio.label == "Workspace").set_value(workspace).run()
        assert not app.exception, f"{workspace}: {[error.message for error in app.exception]}"
        assert app.title[0].value == "TorqueLab"

    next(radio for radio in app.radio if radio.label == "Workspace").set_value("Performance Predictor").run()
    app.number_input[0].set_value(2000.0)
    next(button for button in app.button if button.label == "Estimate acceleration").click().run()
    assert not app.exception
    assert any("Prediction reliability is reduced" in warning.value for warning in app.warning)
