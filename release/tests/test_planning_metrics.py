import numpy as np
import pytest

from uniscp.eval.planning import (
    DEFAULT_THRESHOLDS,
    ade,
    ade_at_tau,
    comfort,
    fde,
    l2_at,
    min_ade,
    pearson,
    planning_report,
    weighted_ade,
)

from conftest import make_records


def test_ade_and_fde():
    target = np.zeros((2, 2))
    prediction = np.array([[3.0, 4.0], [0.0, 0.0]])
    assert ade(prediction, target) == pytest.approx(2.5)
    assert fde(prediction, target) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        ade(prediction, np.zeros((3, 2)))


def test_min_ade_picks_best_mode():
    target = np.zeros((8, 2))
    modes = [np.ones((8, 2)) * 4.0, np.zeros((8, 2))]
    assert min_ade(modes, target) == pytest.approx(0.0)


def test_weighted_ade():
    target = np.zeros((3, 2))
    prediction = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    assert weighted_ade(prediction, target) == pytest.approx(1.0)
    weights = np.array([1.0, 0.0, 0.0])
    assert weighted_ade(prediction, target, weights=weights) == pytest.approx(1.0)
    target_2 = np.zeros((3, 2))
    prediction_2 = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    assert weighted_ade(prediction_2, target_2, weights=[1.0, 0.0, 0.0]) == pytest.approx(1.0)


def test_l2_at_time_buckets():
    target = np.zeros((8, 2))
    prediction = np.array([[2.0 * index, 0.0] for index in range(1, 9)])
    assert l2_at(prediction, target, 1.0) == pytest.approx(4.0)
    assert l2_at(prediction, target, 2.0) == pytest.approx(8.0)
    assert l2_at(prediction, target, 3.0) == pytest.approx(12.0)
    with pytest.raises(ValueError):
        l2_at(prediction, target, 5.0)


def test_comfort_straight_is_one():
    prediction = np.array([[5.0 * index, 0.0] for index in range(1, 9)])
    report = comfort(prediction)
    assert report["score"] == pytest.approx(1.0)
    assert report["lateral_accel_max"] == pytest.approx(0.0, abs=1e-9)
    assert report["jerk_max"] == pytest.approx(0.0, abs=1e-9)
    assert report["curvature_max"] == pytest.approx(0.0, abs=1e-9)


def test_comfort_penalizes_zigzag():
    prediction = np.array([[5.0 * index, 2.0 * (-1) ** index] for index in range(1, 9)])
    report = comfort(prediction)
    assert report["score"] < 1.0
    assert report["curvature_max"] > 0.2


def test_comfort_thresholds_are_configurable():
    prediction = np.array([[5.0 * index, 2.0 * (-1) ** index] for index in range(1, 9)])
    relaxed = comfort(prediction, thresholds={"curvature": 1e6, "lateral_accel": 1e6, "longitudinal_jerk": 1e6})
    assert relaxed["score"] == pytest.approx(1.0)


def test_default_thresholds_match_supplementary():
    assert DEFAULT_THRESHOLDS == {"lateral_accel": 4.89, "longitudinal_jerk": 4.13, "curvature": 0.20}


def test_comfort_resamples_at_10hz():
    times = np.arange(0.5, 4.01, 0.5)
    speed, radius = 6.0, 40.0
    omega = speed / radius
    arc = np.stack([radius * np.sin(omega * times), -radius * (1 - np.cos(omega * times))], axis=1)
    smooth = comfort(arc)
    zigzag = comfort(np.array([[5.0 * index, 2.0 * (-1) ** index] for index in range(1, 9)]))
    assert smooth["score"] == pytest.approx(1.0)
    assert zigzag["score"] < 0.5
    halved = comfort(arc, hz=5.0)
    assert 0.0 <= halved["score"] <= 1.0


def test_ade_at_tau_and_pearson():
    errors = [1.0, 2.0, 3.0]
    scores = [0.1, 0.6, 0.9]
    assert ade_at_tau(errors, scores, 0.5) == pytest.approx(2.5)
    assert ade_at_tau(errors, scores, 0.95) is None
    assert pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert pearson([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]) == pytest.approx(-1.0)
    assert pearson([1.0, 2.0], [3.0, 3.0]) is None
    assert pearson([1.0], [2.0]) is None


def test_planning_report_perfect_predictions():
    gt = make_records(count=3)
    pred = make_records(count=3)
    report, errors = planning_report(gt, pred, rouge_scores=[1.0, 1.0, 1.0], tau=0.5)
    assert report["ADE"] == pytest.approx(0.0)
    assert report["FDE"] == pytest.approx(0.0)
    assert report["Comfort"] == pytest.approx(1.0)
    assert report["L2@1s"] == pytest.approx(0.0)
    assert report["minADE"] is None
    assert report["ADE@tau"] == pytest.approx(0.0)
    assert report["pearson_r"] is None
    assert errors == [0.0, 0.0, 0.0]


def test_planning_report_multimodal():
    gt = make_records(count=2)
    pred = make_records(count=2)
    for record in pred:
        record["trajectories"] = [np.ones((8, 2)) * 3.0, record["waypoints"]]
    report, _ = planning_report(gt, pred)
    assert report["minADE"] == pytest.approx(0.0)
    assert report["ADE"] == pytest.approx(0.0)
