from uniscp.schema import validate_record
from uniscp.vocab import VOCAB


def _record():
    return {
        "sample_id": "city/seq/000001",
        "subset": "city",
        "sequence": "seq",
        "split": "train",
        "frame_idx": 1,
        "caption": {
            "weather": {"condition": "sunny", "illumination": "day"},
            "traffic_light": {"state": "green"},
            "traffic_sign": {"category": "speed_limit"},
            "key_participants": {"primary": "car"},
            "hazard_region": {"type": "construction"},
            "forward_drivability": {"status": "free"},
            "lane_keeping": {"status": "centered"},
            "driving_advice": {"action": "go straight"},
            "explanation": "clear road",
        },
        "waypoints": [[5.0 * step, 0.0] for step in range(1, 9)],
    }


def test_valid_record_has_no_errors():
    assert validate_record(_record()) == []


def test_missing_keys_reported():
    errors = validate_record({"sample_id": "x"})
    assert any("missing key" in error for error in errors)


def test_bad_subset_and_split():
    record = _record()
    record["subset"] = "highway"
    record["split"] = "holdout"
    errors = validate_record(record)
    assert any("bad subset" in error for error in errors)
    assert any("bad split" in error for error in errors)


def test_bad_waypoints():
    record = _record()
    record["waypoints"] = [[1.0, 2.0]] * 7
    assert any("waypoint shape" in error for error in validate_record(record))
    record["waypoints"] = [[float("nan"), 0.0]] * 8
    assert any("non-finite" in error for error in validate_record(record))


def test_vocabulary_violation():
    record = _record()
    record["caption"]["driving_advice"]["action"] = "fly"
    errors = validate_record(record)
    assert any("not in vocabulary" in error for error in errors)


def test_missing_explanation():
    record = _record()
    record["caption"]["explanation"] = "  "
    assert any("explanation" in error for error in validate_record(record))


def test_vocabulary_sizes_match_paper():
    assert len(VOCAB["weather"]) == 5
    assert len(VOCAB["illumination"]) == 4
    assert len(VOCAB["traffic_light"]) == 5
    assert len(VOCAB["traffic_sign"]) == 14
    assert len(VOCAB["participant"]) == 6
    assert len(VOCAB["hazard"]) == 16
    assert len(VOCAB["drivability"]) == 5
    assert len(VOCAB["lane_keeping"]) == 4
    assert len(VOCAB["suggestion"]) == 5
    assert not (set(VOCAB["weather"]) & set(VOCAB["suggestion"]))
