import pytest

from uniscp.annotate.config import AnnotationConfig
from uniscp.annotate.labels import (
    boxes_from_annotations,
    drivability_label,
    hazard_label,
    lane_keeping_label,
    participant_label,
)


def _box(label, center, size=(4.0, 2.0, 1.5)):
    return {"label": label, "center": list(center), "size": list(size), "yaw": 0.0, "num_points": 20}


def test_participant_prefers_nearest_in_path():
    config = AnnotationConfig()
    boxes = [_box("car", (25.0, 0.0, 0.8)), _box("pedestrian", (9.0, 0.5, 0.9), (0.6, 0.6, 1.7))]
    report = participant_label(boxes, config)
    assert report["primary"] == "pedestrian"
    assert report["present"] is True
    assert report["count"] == 2
    assert report["distance"] == pytest.approx(9.01, abs=0.02)


def test_participant_ignores_off_path_and_static():
    config = AnnotationConfig()
    boxes = [_box("car", (20.0, 8.0, 0.8)), _box("vegetation", (12.0, 0.0, 0.8))]
    report = participant_label(boxes, config)
    assert report["primary"] == "none"
    assert report["present"] is False


def test_participant_count_and_confidence():
    config = AnnotationConfig()
    boxes = [_box("car", (12.0, 0.0, 0.8)), _box("cyclist", (18.0, 1.0, 0.9), (1.8, 0.7, 1.3))]
    report = participant_label(boxes, config)
    assert report["primary"] == "car"
    assert report["count"] == 2
    assert report["confidence"] == 1.0


def test_drivability_thresholds():
    config = AnnotationConfig()
    free = {"clearance": 5.0, "occupancy": 0.1, "free_width": 3.2}
    assert drivability_label(free, [], config) == "blocked"
    free = {"clearance": 15.0, "occupancy": 0.1, "free_width": 3.2}
    assert drivability_label(free, [], config) == "constrained"
    free = {"clearance": 25.0, "occupancy": 0.1, "free_width": 3.2}
    assert drivability_label(free, [], config) == "slow"
    free = {"clearance": 38.0, "occupancy": 0.1, "free_width": 3.2}
    assert drivability_label(free, [], config) == "free"


def test_drivability_narrow_corridor_and_blocking_box():
    config = AnnotationConfig()
    assert drivability_label({"clearance": 38.0, "occupancy": 0.1, "free_width": 1.0}, [], config) == "constrained"
    boxes = [_box("car", (6.0, 0.0, 0.8))]
    assert drivability_label({"clearance": 38.0, "occupancy": 0.1, "free_width": 3.2}, boxes, config) == "blocked"


def test_hazard_from_nearest_in_path_object():
    config = AnnotationConfig()
    boxes = [_box("construction", (30.0, 0.0, 0.8)), _box("construction", (12.0, 0.5, 0.8))]
    assert hazard_label(boxes, config) == "construction"
    assert hazard_label([_box("vehicle", (12.0, 0.0, 0.8))], config) == "none"


def test_hazard_pedestrian_crowd():
    config = AnnotationConfig()
    boxes = [_box("pedestrian", (10.0 + index, 0.4, 0.9), (0.6, 0.6, 1.7)) for index in range(3)]
    assert hazard_label(boxes, config) == "pedestrian_crowd"
    assert hazard_label(boxes[:2], config) == "none"


def test_lane_keeping_label():
    config = AnnotationConfig()
    assert lane_keeping_label(None, config) == "not_applicable"
    assert lane_keeping_label({"offset": 0.1, "heading_error": 0.0}, config) == "centered"
    assert lane_keeping_label({"offset": 0.6, "heading_error": 0.0}, config) == "left_deviation"
    assert lane_keeping_label({"offset": -0.6, "heading_error": 0.0}, config) == "right_deviation"


def test_boxes_from_annotations():
    boxes = boxes_from_annotations([{"center": [10, 0, 1], "size": [4, 2, 2], "label": "car"}])
    assert boxes[0]["label"] == "car"
    assert boxes[0]["num_points"] == 10
    assert boxes_from_annotations([{"size": [4, 2, 2]}]) == []
