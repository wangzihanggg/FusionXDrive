import json

import numpy as np
import pytest

from uniscp.anchors import classify_anchor
from uniscp.annotate.actions import (
    ActionModel,
    explanation_template,
    fit_action_model,
    kinematic_action,
)
from uniscp.annotate.config import AnnotationConfig
from uniscp.annotate.fusion import fuse_caption

GEOMETRY = {
    "participants": {"primary": "car", "present": True, "count": 1, "confidence": 1.0},
    "hazard": "none",
    "drivability": "free",
    "lane_keeping": "centered",
    "boxes_source": "lidar_clustering",
}

TEACHER = {
    "weather": {"condition": "sunny", "illumination": "day"},
    "traffic_light": {"state": "green"},
    "traffic_sign": {"category": "stop"},
    "explanation": "the light is green and the lane is clear",
}


def test_fusion_uses_teacher_for_appearance_and_geometry_for_interaction():
    caption, provenance, disagreements = fuse_caption(GEOMETRY, teacher=TEACHER, action="go straight")
    assert caption["weather"] == {"condition": "sunny", "illumination": "day"}
    assert caption["traffic_sign"]["category"] == "stop"
    assert caption["key_participants"]["primary"] == "car"
    assert caption["driving_advice"]["action"] == "go straight"
    assert provenance["weather"] == "teacher_vlm"
    assert provenance["key_participants"] == "lidar_clustering"
    assert provenance["forward_drivability"] == "lidar_geometry"
    assert provenance["driving_advice"] == "trajectory_supervision"
    assert disagreements == []


def test_fusion_dataset_annotation_overrides_teacher_and_logs_disagreement():
    dataset = {"weather": {"condition": "rainy", "illumination": "dusk"}}
    caption, provenance, disagreements = fuse_caption(GEOMETRY, teacher=TEACHER, dataset=dataset,
                                                       action="go straight")
    assert caption["weather"] == {"condition": "rainy", "illumination": "dusk"}
    assert provenance["weather"] == "dataset_annotation"
    fields = {item["field"] for item in disagreements}
    assert "weather" in fields
    assert any(item["field"] == "weather" and item["other"] == "sunny" for item in disagreements)


def test_fusion_requires_weather_without_teacher_or_default():
    with pytest.raises(ValueError):
        fuse_caption(GEOMETRY, teacher={}, action="go straight")


def test_fusion_config_defaults_allow_offline_annotation():
    config = AnnotationConfig(default_weather="cloudy", default_illumination="day")
    caption, provenance, _ = fuse_caption(GEOMETRY, teacher={}, action="stop", config=config)
    assert caption["weather"] == {"condition": "cloudy", "illumination": "day"}
    assert provenance["weather"] == "config_default"
    assert caption["traffic_light"]["state"] == "absent"
    assert caption["traffic_sign"]["category"] == "none"


def test_fusion_explanation_falls_back_to_template():
    teacher = dict(TEACHER, explanation="")
    caption, provenance, _ = fuse_caption(GEOMETRY, teacher=teacher, action="slow down")
    assert provenance["explanation"] == "template"
    assert caption["explanation"].startswith("slow down")


def test_fusion_grounding_provides_sign_when_teacher_missing():
    teacher = {"weather": {"condition": "sunny", "illumination": "day"}, "explanation": "clear"}
    caption, provenance, _ = fuse_caption(GEOMETRY, teacher=teacher,
                                          grounding={"traffic_sign": "yield"}, action="go straight")
    assert caption["traffic_sign"]["category"] == "yield"
    assert provenance["traffic_sign"] == "open_vocab_grounding"


def test_kinematic_action_matches_anchor_classifier():
    straight = np.array([[5.0 * index, 0.0] for index in range(1, 9)])
    left = np.array([[5.0 * index, index * 0.5] for index in range(1, 9)])
    right = np.array([[5.0 * index, -index * 0.5] for index in range(1, 9)])
    stopped = np.zeros((8, 2))
    crawling = np.array([[0.5 * index, 0.0] for index in range(1, 9)])

    # One rule only: the bootstrap label must equal the anchor classifier applied to
    # the same trajectory, so the annotation and the planner cannot drift apart.
    for trajectory in (straight, left, right, stopped, crawling):
        assert kinematic_action(trajectory) == classify_anchor(trajectory)

    assert kinematic_action(straight) == "go straight"
    assert kinematic_action(left) == "turn left"
    assert kinematic_action(right) == "turn right"
    assert kinematic_action(stopped) == "stop"
    # "slow down" needs the fitted anchor set (anchor_actions), never a single frame.
    assert kinematic_action(crawling) == "go straight"


def test_action_model_roundtrip(tmp_path):
    anchors = np.stack([np.array([[5.0 * i, 0.0] for i in range(1, 9)]),
                        np.array([[2.0 * i, 0.0] for i in range(1, 9)])])
    model = ActionModel(anchors, ["go straight", "slow down"])
    path = tmp_path / "actions.json"
    path.write_text(json.dumps(model.to_dict()), encoding="utf-8")
    loaded = ActionModel.from_file(str(path))
    assert loaded.action(anchors[0]) == "go straight"
    assert loaded.action(anchors[1]) == "slow down"
    with pytest.raises(ValueError):
        ActionModel(anchors, ["go straight"])


def test_fit_action_model_uses_training_split_only():
    rng = np.random.RandomState(0)
    records = []
    for index in range(12):
        base = np.array([[5.0 * step, 0.0] for step in range(1, 9)])
        noise = rng.normal(scale=0.1, size=base.shape)
        records.append({"split": "train", "waypoints": (base + noise).tolist()})
    for index in range(6):
        records.append({"split": "test", "waypoints": np.zeros((8, 2)).tolist()})
    model = fit_action_model(records, k=2, seed=0)
    assert len(model.actions) == 2
    assert model.actions[0] == "go straight"


def test_explanation_template_mentions_blocking_reason():
    assert "blocked" in explanation_template("stop", "none", "blocked", "none")
    assert "construction" in explanation_template("slow down", "construction", "free", "car")
    assert "clear corridor" in explanation_template("go straight", "none", "free", "none")
