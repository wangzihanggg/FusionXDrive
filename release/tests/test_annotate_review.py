import json

import pytest

from uniscp.annotate.review import agreement_report, flatten, select_review_set


def _caption(condition="sunny", illumination="day", action="go straight"):
    return {
        "weather": {"condition": condition, "illumination": illumination},
        "traffic_light": {"state": "green"},
        "traffic_sign": {"category": "none"},
        "key_participants": {"primary": "car"},
        "hazard_region": {"type": "none"},
        "forward_drivability": {"status": "free"},
        "lane_keeping": {"status": "centered"},
        "driving_advice": {"action": action},
        "explanation": "clear",
    }


def _write_root(tmp_path):
    root = tmp_path / "annotated"
    for subset in ("city", "rural"):
        directory = root / subset
        directory.mkdir(parents=True)
        frames = []
        for index in range(6):
            condition = "foggy" if index < 2 else "sunny"
            illumination = "night" if index % 2 else "day"
            frames.append({"frame_idx": index, "timestamp": index * 0.5,
                           "caption": _caption(condition, illumination)})
        payload = {"subset": subset, "sequence": "%s_seq" % subset, "frames": frames}
        (directory / ("%s_seq.json" % subset)).write_text(json.dumps(payload), encoding="utf-8")
    return str(root)


def test_flatten_builds_sample_ids(tmp_path):
    root = _write_root(tmp_path)
    records = flatten(root)
    assert len(records) == 12
    assert records[0]["sample_id"] == "city/city_seq/000000"
    assert records[0]["condition"] == "foggy/day"
    assert {record["subset"] for record in records} == {"city", "rural"}


def test_select_review_set_writes_csv_with_oversampling(tmp_path):
    root = _write_root(tmp_path)
    out = tmp_path / "review.csv"
    report = select_review_set(root, str(out), n=4, seed=0, oversample={"fog": 3, "night": 3})
    assert report["total"] == 12
    assert report["selected"] >= 4
    lines = out.read_text().strip().splitlines()
    assert lines[0].startswith("sample_id")
    assert len(lines) - 1 == report["selected"]


def test_agreement_report_perfect_and_imperfect(tmp_path):
    auto_path = tmp_path / "auto.json"
    reviewed_path = tmp_path / "reviewed.json"
    automatic = [{"weather": {"condition": "sunny", "illumination": "day"},
                  "traffic_light": {"state": "green"},
                  "traffic_sign": {"category": "none"},
                  "key_participants": {"primary": "car"},
                  "hazard_region": {"type": "none"},
                  "forward_drivability": {"status": "free"},
                  "lane_keeping": {"status": "centered"},
                  "driving_advice": {"action": "go straight"}} for _ in range(4)]
    reviewed = json.loads(json.dumps(automatic))
    auto_path.write_text(json.dumps(automatic), encoding="utf-8")
    reviewed_path.write_text(json.dumps(reviewed), encoding="utf-8")
    report = agreement_report(str(auto_path), str(reviewed_path))
    assert report["per_field"]["driving_advice.action"]["kappa"] == pytest.approx(1.0)
    assert report["correction_rate"]["rate"] == pytest.approx(0.0)

    reviewed[0]["driving_advice"]["action"] = "stop"
    reviewed_path.write_text(json.dumps(reviewed), encoding="utf-8")
    report = agreement_report(str(auto_path), str(reviewed_path))
    assert report["correction_rate"]["corrected"] >= 1
    assert report["per_field"]["driving_advice.action"]["agreement"] < 1.0
