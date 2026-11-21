import json

import pytest

from uniscp.ingest import load_raw_root, load_raw_sequence


def _sequence(**overrides):
    payload = {
        "subset": "city",
        "sequence": "seq_00",
        "route": "r0",
        "session": "s0",
        "frames": [
            {"frame_idx": 0, "timestamp": 0.0, "pose": {"x": 0.0, "y": 0.0, "heading": 0.0}},
            {"frame_idx": 1, "timestamp": 0.5, "pose": {"x": 4.0, "y": 0.0, "heading": 0.0}},
            {"frame_idx": 2, "timestamp": 1.0, "pose": {"x": 8.0, "y": 0.0, "heading": 0.0}},
        ],
    }
    payload.update(overrides)
    return payload


def test_load_raw_sequence_builds_track(tmp_path):
    path = tmp_path / "seq.json"
    path.write_text(json.dumps(_sequence()), encoding="utf-8")
    sequence = load_raw_sequence(str(path))
    assert sequence["track"].duration == pytest.approx(1.0)
    assert sequence["track"].x[-1] == pytest.approx(8.0)
    assert len(sequence["frames"]) == 3


def test_quaternion_pose_is_supported(tmp_path):
    payload = _sequence()
    for frame in payload["frames"]:
        frame["pose"] = {"x": frame["pose"]["x"], "y": 0.0, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0}
    path = tmp_path / "seq.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    sequence = load_raw_sequence(str(path))
    assert abs(sequence["track"].heading[0]) < 1e-9


def test_yaw_ned_pose_is_supported(tmp_path):
    payload = _sequence()
    for frame in payload["frames"]:
        frame["pose"] = {"x": frame["pose"]["x"], "y": 0.0, "yaw_ned": 0.0}
    path = tmp_path / "seq.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    sequence = load_raw_sequence(str(path))
    assert sequence["track"].heading[0] == pytest.approx(1.5707963, abs=1e-6)


def test_missing_pose_raises(tmp_path):
    payload = _sequence()
    payload["frames"][0]["pose"] = {}
    path = tmp_path / "seq.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_raw_sequence(str(path))


def test_unknown_subset_raises(tmp_path):
    payload = _sequence(subset="highway")
    path = tmp_path / "seq.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_raw_sequence(str(path))


def test_load_raw_root_orders_sequences(tmp_path):
    for subset in ("city", "rural", "campus"):
        (tmp_path / subset).mkdir()
        payload = _sequence(subset=subset, sequence="%s_seq" % subset)
        (tmp_path / subset / "seq.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_raw_root(str(tmp_path / "missing"))
    sequences = load_raw_root(str(tmp_path))
    assert [sequence["subset"] for sequence in sequences] == ["city", "rural", "campus"]
