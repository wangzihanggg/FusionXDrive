import json

import numpy as np
import pytest

from uniscp.annotate.config import AnnotationConfig
from uniscp.annotate.pipeline import annotate_root, main
from uniscp.annotate.teacher import StubTeacher
from uniscp.build import build_benchmark, load_benchmark

CALIB = {
    "K": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
    "T_cam_ego": [[0.0, -1.0, 0.0, 0.0],
                  [0.0, 0.0, -1.0, 0.0],
                  [1.0, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]],
    "width": 640,
    "height": 480,
}


def _scene_points():
    grid_x = np.arange(0.0, 40.0, 1.0)
    grid_y = np.arange(-5.0, 5.0, 1.0)
    xx, yy = np.meshgrid(grid_x, grid_y, indexing="ij")
    ground = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    axis = [np.arange(-2.0, 2.0, 0.4), np.arange(-1.0, 1.0, 0.4), np.arange(0.0, 1.6, 0.4)]
    car = np.stack(np.meshgrid(*axis, indexing="ij"), axis=-1).reshape(-1, 3) + np.array([12.0, 0.0, 0.8])
    return np.vstack([ground, car]).astype(np.float32)


def _write_source(tmp_path, frame_overrides=None):
    source = tmp_path / "source"
    subset_dir = source / "city"
    data_dir = subset_dir / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "calib.json").write_text(json.dumps(CALIB), encoding="utf-8")
    np.save(data_dir / "points.npy", _scene_points())
    (data_dir / "frame.jpg").write_bytes(b"fake-jpeg")
    for sequence_index in range(3):
        frames = []
        for index in range(12):
            frame = {
                "frame_idx": index,
                "timestamp": index * 0.5,
                "pose": {"x": 4.0 * index, "y": 0.0, "heading": 0.0},
                "files": {"lidar": "data/points.npy", "calib": "data/calib.json", "image": "data/frame.jpg"},
            }
            if frame_overrides:
                frame.update(frame_overrides)
            frames.append(frame)
        payload = {
            "subset": "city",
            "sequence": "city_seq_%02d" % sequence_index,
            "route": "r%d" % sequence_index,
            "session": "s%d" % sequence_index,
            "frames": frames,
        }
        path = subset_dir / ("city_seq_%02d.json" % sequence_index)
        path.write_text(json.dumps(payload), encoding="utf-8")
    return str(source), str(path)


def test_annotate_root_end_to_end(tmp_path):
    source, _ = _write_source(tmp_path)
    out = tmp_path / "annotated"
    manifest = annotate_root(source, str(out), config=AnnotationConfig(), teacher=StubTeacher())

    assert manifest["num_sequences"] == 3
    assert manifest["num_frames"] == 33
    assert manifest["frames_without_horizon"] == 21
    assert manifest["dropped_no_future"] == 3
    assert manifest["teacher"] == "StubTeacher"
    assert manifest["field_sources"]["forward_drivability"] == {"lidar_geometry": 33}
    assert manifest["errors"] == []

    annotated = json.loads((out / "city" / "city_seq_00.json").read_text())
    assert len(annotated["frames"]) == 11
    frame = annotated["frames"][0]
    caption = frame["caption"]
    assert caption["weather"] == {"condition": "sunny", "illumination": "day"}
    assert caption["key_participants"]["primary"] == "car"
    assert caption["forward_drivability"]["status"] == "constrained"
    assert caption["lane_keeping"]["status"] == "not_applicable"
    assert caption["traffic_sign"]["category"] == "none"
    assert caption["driving_advice"]["action"] == "go straight"
    assert caption["explanation"]
    assert frame["annotation"]["boxes_source"] == "lidar_clustering"
    assert frame["flags"]["dynamic_participants"] is True


def test_annotated_output_feeds_benchmark_builder(tmp_path):
    source, _ = _write_source(tmp_path)
    out = tmp_path / "annotated"
    annotate_root(source, str(out), config=AnnotationConfig(), teacher=StubTeacher())
    release = tmp_path / "release"
    manifest = build_benchmark(str(out), str(release), version="1.0.0", seed=0,
                               k_anchors=2, review_size=2)
    assert manifest["num_records"] == 33
    records = load_benchmark(str(release / "uniscp-1.0.0.jsonl"))
    sample = records[0]
    assert len(sample["waypoints"]) == 8
    assert sample["caption"]["driving_advice"]["action"] == "go straight"
    assert sample["split"] in {"train", "val", "test"}


def test_annotation_is_deterministic(tmp_path):
    source, _ = _write_source(tmp_path)
    first = annotate_root(source, str(tmp_path / "a"), teacher=StubTeacher())
    second = annotate_root(source, str(tmp_path / "b"), teacher=StubTeacher())
    assert [item["sha256"] for item in first["files"]] == [item["sha256"] for item in second["files"]]
    assert (tmp_path / "a" / "city" / "city_seq_01.json").read_bytes() == \
           (tmp_path / "b" / "city" / "city_seq_01.json").read_bytes()


def test_dataset_annotations_override_appearance_fields_only(tmp_path):
    override = {"annotations": {
        "caption": {"weather": {"condition": "rainy", "illumination": "dusk"},
                    "driving_advice": {"action": "slow down"}},
    }}
    source, _ = _write_source(tmp_path, frame_overrides=override)
    out = tmp_path / "annotated"
    annotate_root(source, str(out), teacher=StubTeacher())
    annotated = json.loads((out / "city" / "city_seq_00.json").read_text())
    frame = annotated["frames"][0]
    # Appearance-centric fields still prefer the source annotation ...
    assert frame["caption"]["weather"] == {"condition": "rainy", "illumination": "dusk"}
    assert frame["annotation"]["provenance"]["weather"] == "dataset_annotation"
    assert any(item["field"] == "weather" for item in frame["annotation"]["disagreements"])
    # ... but driving advice is supervised from the future trajectory (paper Section 4.1),
    # so the source label only shows up as a logged disagreement.
    assert frame["caption"]["driving_advice"]["action"] == "go straight"
    assert frame["annotation"]["provenance"]["driving_advice"] == "trajectory_supervision"
    assert any(item["field"] == "driving_advice" for item in frame["annotation"]["disagreements"])


def test_teacher_failure_drops_frames(tmp_path):
    source, _ = _write_source(tmp_path)
    with pytest.raises(ValueError):
        annotate_root(source, str(tmp_path / "out"), teacher=StubTeacher(error=RuntimeError("boom")))


def test_pipeline_cli(tmp_path, capsys):
    source, _ = _write_source(tmp_path)
    out = tmp_path / "cli_out"
    manifest = main(["--source", source, "--out", str(out), "--teacher", "stub",
                     "--detector", "none", "--version", "cli"])
    assert manifest["num_frames"] == 33
    assert manifest["frames_without_horizon"] == 21
    assert manifest["dropped_no_future"] == 3
    assert (out / "annotation_manifest.json").exists()
    printed = capsys.readouterr().out
    assert '"num_sequences": 3' in printed


def test_pipeline_cli_defaults_require_the_paper_models(tmp_path):
    source, _ = _write_source(tmp_path)
    # The teacher defaults to Qwen2.5-VL-72B behind an endpoint: no endpoint, no run.
    with pytest.raises(ValueError, match="teacher-endpoint"):
        main(["--source", source, "--out", str(tmp_path / "a")])
    # The detector defaults to Grounding DINO: checkpoints are required unless disabled.
    with pytest.raises(ValueError, match="detector-checkpoint"):
        main(["--source", source, "--out", str(tmp_path / "b"), "--teacher", "stub"])
