import sqlite3

import pytest

import torquelab_ml
from torquelab import prepare_dataset as compatibility_prepare_dataset
from torquelab_ml.config import EXPANDED_FEATURES
from torquelab_ml.features import prediction_frame
from torquelab_ml.source import DataIngestionError, prepare_dataset
from torquelab_ui.loader import ArtifactLoadError, load_analysis


def test_compatibility_module_forwards_to_focused_ml_modules():
    assert compatibility_prepare_dataset is torquelab_ml.prepare_dataset
    assert torquelab_ml.prepare_dataset.__module__ == "torquelab_ml.source"
    assert torquelab_ml.predict_vehicle.__module__ == "torquelab_ml.inference"
    assert torquelab_ml.group_conformal_calibration.__module__ == "torquelab_ml.calibration"


def test_feature_builder_remains_the_shared_training_inference_contract():
    row = prediction_frame(300, 200 * torquelab_ml.LBFT_TO_NM,
                           3000 * torquelab_ml.LB_TO_KG, "rwd")

    assert row.columns.tolist() == EXPANDED_FEATURES
    assert row.loc[0, "drivetrain"] == "RWD"


def test_source_reader_returns_a_structured_error_for_missing_database(tmp_path):
    with pytest.raises(DataIngestionError, match="Could not read source database"):
        prepare_dataset(tmp_path / "missing.sqlite")


def test_source_reader_rejects_an_incompatible_cars_schema(tmp_path):
    database = tmp_path / "wrong-schema.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE cars (car_id TEXT, model TEXT)")

    with pytest.raises(DataIngestionError, match="missing required columns"):
        prepare_dataset(database)


def test_analysis_loader_wraps_source_failures_at_the_application_boundary(tmp_path):
    with pytest.raises(ArtifactLoadError, match="Could not load TorqueLab analysis"):
        load_analysis(tmp_path / "empty-artifacts", tmp_path / "missing.sqlite")
