import json
import math

import pytest

from uniscp.vocab import VOCAB


def raw_caption(**overrides):
    caption = {
        "weather": {"condition": "clear sky", "illumination": "dark"},
        "traffic_light": {"state": "green light"},
        "traffic_sign": {"category": "speed limit sign"},
        "key_participants": {"primary": "sedan"},
        "hazard_region": {"type": "roadwork"},
        "forward_drivability": {"status": "clear"},
        "lane_keeping": {"status": "in lane"},
        "driving_advice": {"action": "continue straight"},
        "explanation": "the lane ahead is clear and the light is green",
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(caption.get(key), dict):
            caption[key].update(value)
        else:
            caption[key] = value
    return caption


def straight_frames(count=12, speed=8.0, dt=0.5, heading=0.0, start=0.0, caption=None, dynamic=True):
    frames = []
    for index in range(count):
        timestamp = start + index * dt
        frames.append({
            "frame_idx": index,
            "timestamp": timestamp,
            "pose": {
                "x": speed * math.cos(heading) * index * dt,
                "y": speed * math.sin(heading) * index * dt,
                "heading": heading,
            },
            "sensors": {
                "camera": "frames/%06d.jpg" % index,
                "lidar": "lidar/%06d.bin" % index,
                "radar": "radar/%06d.bin" % index,
            },
            "caption": caption or raw_caption(),
            "flags": {"dynamic_participants": dynamic},
        })
    return frames


def make_raw_root(tmp_path, per_subset=2, frames=12):
    root = tmp_path / "raw"
    for subset in ("city", "rural", "campus"):
        (root / subset).mkdir(parents=True, exist_ok=True)
        for index in range(per_subset):
            sequence = {
                "subset": subset,
                "sequence": "%s_seq_%02d" % (subset, index),
                "route": "%s_route_%d" % (subset, index % per_subset),
                "session": "%s_session_%d" % (subset, index % per_subset),
                "frames": straight_frames(count=frames),
            }
            path = root / subset / ("%s_seq_%02d.json" % (subset, index))
            path.write_text(json.dumps(sequence), encoding="utf-8")
    return str(root)


def make_records(count=4, subsets=("city",), waypoints=None, split="test"):
    records = []
    for index in range(count):
        subset = subsets[index % len(subsets)]
        records.append({
            "sample_id": "%s/%s/%06d" % (subset, "seq", index),
            "subset": subset,
            "sequence": "seq",
            "split": split,
            "frame_idx": index,
            "caption": {
                "weather": {"condition": "sunny", "illumination": "day"},
                "traffic_light": {"state": "green"},
                "traffic_sign": {"category": "speed_limit"},
                "key_participants": {"primary": "car"},
                "hazard_region": {"type": "construction"},
                "forward_drivability": {"status": "free"},
                "lane_keeping": {"status": "centered"},
                "driving_advice": {"action": "go straight"},
                "explanation": "road is clear",
            },
            "waypoints": waypoints or [[5.0 * step, 0.0] for step in range(1, 9)],
        })
    return records


@pytest.fixture
def vocab():
    return {key: list(values) for key, values in VOCAB.items()}
