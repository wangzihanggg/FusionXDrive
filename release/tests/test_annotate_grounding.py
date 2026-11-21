import numpy as np
import pytest

from uniscp.annotate.config import AnnotationConfig
from uniscp.annotate.geometry3d import project_points
from uniscp.annotate.grounding import (
    GroundingDinoSamDetector,
    StubDetector,
    boxes_from_detections,
    phrases,
    sign_from_detections,
)
from uniscp.vocab import VOCAB

CALIB = {
    "K": np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
    "T_cam_ego": np.array([[0.0, -1.0, 0.0, 0.0],
                           [0.0, 0.0, -1.0, 0.0],
                           [1.0, 0.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0, 1.0]]),
    "width": 640,
    "height": 480,
}
VOCABULARY = {key: list(values) for key, values in VOCAB.items()}


def _car_points(center=(12.0, 0.0, 0.8), size=(4.0, 2.0, 1.6), step=0.25):
    center = np.asarray(center, dtype=float)
    size = np.asarray(size, dtype=float)
    axis = [np.arange(-size[index] / 2.0, size[index] / 2.0 + 1e-9, step) for index in range(3)]
    return np.stack(np.meshgrid(*axis, indexing="ij"), axis=-1).reshape(-1, 3) + center


def _bbox_for(points, padding=2.0):
    uv, depth, valid = project_points(points, CALIB)
    uv = uv[valid]
    return [float(uv[:, 0].min() - padding), float(uv[:, 1].min() - padding),
            float(uv[:, 0].max() + padding), float(uv[:, 1].max() + padding)]


def test_phrases_excludes_none_and_covers_classes():
    pool = phrases(VOCABULARY)
    assert "none" not in pool
    for label in ("car", "pedestrian", "construction", "stop"):
        assert label in pool
    assert pool == sorted(pool)


def test_boxes_from_detections_recovers_3d_extent():
    points = _car_points()
    bbox = _bbox_for(points)
    detections = [{"label": "car", "box": bbox, "score": 0.9}]
    boxes = boxes_from_detections(detections, points, CALIB, AnnotationConfig(), VOCABULARY)
    assert len(boxes) == 1
    box = boxes[0]
    assert box["label"] == "car"
    assert box["size"][0] == pytest.approx(4.0, abs=0.3)
    assert box["center"][0] == pytest.approx(12.0, abs=0.3)
    assert box["score"] == pytest.approx(0.9)


def test_boxes_from_detections_skips_small_boxes_and_few_points():
    points = _car_points()
    bbox = _bbox_for(points)
    config = AnnotationConfig()
    assert boxes_from_detections([{"label": "car", "box": [0, 0, 3, 3]}], points, CALIB, config, VOCABULARY) == []
    thin = _car_points(size=(4.0, 2.0, 1.6), step=6.0)
    assert boxes_from_detections([{"label": "car", "box": bbox}], thin, CALIB, config, VOCABULARY) == []


def test_boxes_from_detections_deduplicates_overlap():
    points = _car_points()
    bbox = _bbox_for(points)
    detections = [{"label": "car", "box": bbox, "score": 0.9},
                  {"label": "car", "box": bbox, "score": 0.5}]
    boxes = boxes_from_detections(detections, points, CALIB, AnnotationConfig(), VOCABULARY)
    assert len(boxes) == 1


def test_boxes_from_detections_maps_hazard_label():
    points = _car_points()
    bbox = _bbox_for(points)
    boxes = boxes_from_detections([{"label": "roadwork", "box": bbox}], points, CALIB, AnnotationConfig(), VOCABULARY)
    assert boxes[0]["label"] == "construction"


def test_sign_from_detections_picks_best_score():
    detections = [{"label": "stop", "box": [0, 0, 10, 10], "score": 0.4},
                  {"label": "speed limit sign", "box": [0, 0, 10, 10], "score": 0.8},
                  {"label": "none", "box": [0, 0, 1, 1], "score": 0.99}]
    assert sign_from_detections(detections, VOCABULARY) == "speed_limit"
    assert sign_from_detections([], VOCABULARY) is None


def test_stub_detector():
    detector = StubDetector(by_image={"a.jpg": [{"label": "car", "box": [0, 0, 5, 5], "score": 1.0}]})
    assert detector.detect("/x/a.jpg", ["car"])[0]["label"] == "car"
    assert detector.calls[0][1] == ("car",)


def test_grounding_detector_requires_checkpoints():
    with pytest.raises(ValueError):
        GroundingDinoSamDetector(None, None)
    detector = GroundingDinoSamDetector("config.py", "weights.pth")
    try:
        import groundingdino  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            detector.detect("image.jpg", ["car"])
