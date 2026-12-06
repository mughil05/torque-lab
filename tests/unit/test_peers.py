import pytest

from torquelab_ml import comparable_vehicles, peer_performance_summary
from torquelab_ml import TARGET, input_reliability, input_support, prediction_frame


def test_nearest_vehicle_selection_is_deterministic_and_excludes_query_record(synthetic_training_data):
    data = synthetic_training_data
    query = data.iloc[0]
    first = comparable_vehicles(data, query, limit=5, exclude_car_id=query.car_id)
    second = comparable_vehicles(data.sample(frac=1, random_state=22), query,
                                 limit=5, exclude_car_id=query.car_id)
    assert query.car_id not in set(first.car_id)
    assert first.car_id.tolist() == second.car_id.tolist()
    assert first.similarity_distance.is_monotonic_increasing
    assert len(first) == 5


def test_peer_benchmark_distinguishes_prediction_from_observed_peer_times(synthetic_training_data):
    peers = comparable_vehicles(synthetic_training_data, synthetic_training_data.iloc[0], limit=7)
    summary = peer_performance_summary(peers, reference_seconds=5.0)
    assert summary["peer_count"] == 7
    assert summary["observed_peer_median_s"] == pytest.approx(peers[TARGET].median())
    assert 0 <= summary["faster_than_peer_fraction"] <= 1


def test_joint_reliability_reference_uses_training_only_and_flags_extrapolation(synthetic_training_data):
    support = input_support(synthetic_training_data.iloc[:30])
    known = synthetic_training_data.iloc[[22]]
    known_row = prediction_frame(known.iloc[0].power_hp, known.iloc[0].torque_nm,
                                known.iloc[0].weight_kg, known.iloc[0].drivetrain)
    assert not input_reliability(support, known_row)["is_out_of_distribution"]
    outside = prediction_frame(2500, known.iloc[0].torque_nm, known.iloc[0].weight_kg,
                               known.iloc[0].drivetrain)
    assessment = input_reliability(support, outside)
    assert assessment["is_out_of_distribution"]
    assert "power_hp" in assessment["outside_features"]
    assert "reliability is reduced" in assessment["message"]
