import hashlib
import json

import pytest

from uniscp.build import build_benchmark, load_benchmark
from uniscp.splits import check_leakage

from conftest import make_raw_root, straight_frames


def _digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_build_end_to_end(tmp_path):
    raw_root = make_raw_root(tmp_path, per_subset=2, frames=12)
    out_dir = tmp_path / "release"
    manifest = build_benchmark(str(raw_root), str(out_dir), version="1.0.0", seed=0,
                               k_anchors=4, review_size=10)

    assert manifest["num_records"] == 24
    assert manifest["num_sequences"] == 6

    data_path = out_dir / "uniscp-1.0.0.jsonl"
    assert data_path.exists()
    records = load_benchmark(str(data_path))
    assert len(records) == 24
    assert not any(check_leakage(records).values())
    assert {record["split"] for record in records} <= {"train", "val", "test"}
    assert all(record["anchor_id"] is not None for record in records)
    assert all(record["anchor_action"] in
               {"go straight", "slow down", "stop", "turn left", "turn right"} for record in records)

    manifest_on_disk = json.loads((out_dir / "manifest-1.0.0.json").read_text())
    assert manifest_on_disk["num_records"] == 24
    for name, meta in manifest_on_disk["files"].items():
        assert _digest(str(out_dir / name)) == meta["sha256"]
        assert (out_dir / name).stat().st_size == meta["bytes"]

    stats = json.loads((out_dir / "stats-1.0.0.json").read_text())
    assert stats["total_frames"] == 24
    assert stats["frames_with_dynamic_participants"] == 24
    assert stats["city_sequences"] == 2
    assert stats["dropped"]["no_future_coverage"] == 6 * 8
    assert stats["condition_joint_classes"] == 1

    anchors = json.loads((out_dir / "anchors-1.0.0.json").read_text())
    assert anchors["k"] == 4
    assert len(anchors["anchors"]) == 4

    review = json.loads((out_dir / "review_sample-1.0.0.json").read_text())
    assert 10 <= review["size"] <= 24
    assert len(set(review["sample_ids"])) == review["size"]

    sample = records[0]
    assert sample["caption"]["weather"]["condition"] == "sunny"
    assert sample["caption"]["weather"]["illumination"] == "night"
    assert sample["caption"]["traffic_light"]["state"] == "green"
    assert sample["caption"]["traffic_sign"]["category"] == "speed_limit"
    assert sample["caption"]["key_participants"]["primary"] == "car"
    assert sample["caption"]["hazard_region"]["type"] == "construction"
    assert sample["caption"]["forward_drivability"]["status"] == "free"
    assert sample["caption"]["lane_keeping"]["status"] == "centered"
    assert sample["caption"]["driving_advice"]["action"] == "go straight"
    assert len(sample["waypoints"]) == 8


def test_build_writes_split_file(tmp_path):
    raw_root = make_raw_root(tmp_path, per_subset=2, frames=12)
    out_dir = tmp_path / "split"
    build_benchmark(str(raw_root), str(out_dir), seed=3, k_anchors=4, review_size=2)
    splits = json.loads((out_dir / "splits-1.0.0.json").read_text())
    assert set(splits["sequences"].values()) <= {"train", "val", "test"}
    records = load_benchmark(str(out_dir / "uniscp-1.0.0.jsonl"))
    for record in records:
        key = "%s/%s" % (record["subset"], record["sequence"])
        assert splits["sequences"][key] == record["split"]


def test_build_reuses_split_file(tmp_path):
    raw_root = make_raw_root(tmp_path, per_subset=2, frames=12)
    first = tmp_path / "first"
    build_benchmark(str(raw_root), str(first), seed=0, k_anchors=4, review_size=2)
    split_file = str(first / "splits-1.0.0.json")
    second = tmp_path / "second"
    build_benchmark(str(raw_root), str(second), seed=99, k_anchors=4, review_size=2,
                    split_file=split_file)
    left = json.loads((first / "splits-1.0.0.json").read_text())["sequences"]
    right = json.loads((second / "splits-1.0.0.json").read_text())["sequences"]
    assert left == right


def test_build_rejects_incomplete_split_file(tmp_path):
    raw_root = make_raw_root(tmp_path, per_subset=2, frames=12)
    out_dir = tmp_path / "partial"
    build_benchmark(str(raw_root), str(out_dir), seed=0, k_anchors=4, review_size=2,
                    split_file=None)
    payload = json.loads((out_dir / "splits-1.0.0.json").read_text())
    payload["sequences"].pop(next(iter(payload["sequences"])))
    bad = tmp_path / "bad_splits.json"
    bad.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        build_benchmark(str(raw_root), str(tmp_path / "bad"), seed=0, k_anchors=4, review_size=2,
                        split_file=str(bad))


def test_build_is_deterministic(tmp_path):
    raw_root = make_raw_root(tmp_path, per_subset=2, frames=12)
    first = build_benchmark(str(raw_root), str(tmp_path / "a"), seed=5, k_anchors=4, review_size=5)
    second = build_benchmark(str(raw_root), str(tmp_path / "b"), seed=5, k_anchors=4, review_size=5)
    assert first["files"]["uniscp-1.0.0.jsonl"]["sha256"] == second["files"]["uniscp-1.0.0.jsonl"]["sha256"]
    assert first["component_assignment"] == second["component_assignment"]


def test_build_keeps_shared_routes_in_one_split(tmp_path):
    root = tmp_path / "raw"
    for subset in ("city", "rural", "campus"):
        (root / subset).mkdir(parents=True)
    for subset in ("city", "rural", "campus"):
        for index in range(2):
            payload = {
                "subset": subset,
                "sequence": "%s_seq_%d" % (subset, index),
                "route": "%s_shared_route" % subset,
                "session": "%s_shared_session" % subset,
                "frames": straight_frames(count=12),
            }
            (root / subset / ("seq_%d.json" % index)).write_text(json.dumps(payload), encoding="utf-8")
    manifest = build_benchmark(str(root), str(tmp_path / "out"), seed=0, k_anchors=2, review_size=2)
    assert manifest["num_components"] == 3
    records = load_benchmark(str(tmp_path / "out" / "uniscp-1.0.0.jsonl"))
    by_route = {}
    for record in records:
        by_route.setdefault(record["route"], set()).add(record["split"])
    assert all(len(splits) == 1 for splits in by_route.values())


def test_build_cli_main(tmp_path, capsys):
    from uniscp.build import main as build_main

    raw_root = make_raw_root(tmp_path, per_subset=2, frames=12)
    out_dir = tmp_path / "cli"
    manifest = build_main([
        "--raw-root", str(raw_root),
        "--out-dir", str(out_dir),
        "--version", "cli",
        "--seed", "1",
        "--k-anchors", "4",
        "--review-size", "8",
    ])
    assert manifest["num_records"] == 24
    assert (out_dir / "uniscp-cli.jsonl").exists()
    printed = capsys.readouterr().out
    assert '"num_records": 24' in printed


def test_build_drops_sequences_without_future(tmp_path):
    root = tmp_path / "raw"
    for subset in ("city", "rural", "campus"):
        (root / subset).mkdir(parents=True)
    payload = {"subset": "city", "sequence": "short", "frames": straight_frames(count=3)}
    (root / "city" / "seq.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        build_benchmark(str(root), str(tmp_path / "out"), k_anchors=2)
