import json
import struct

import numpy as np
import pytest

from uniscp.annotate import teacher as teacher_module
from uniscp.annotate.bev import render_bev
from uniscp.annotate.review import FIELDS
from uniscp.audit import correction_rate
from uniscp.vocab import VOCAB


def _png_size(payload):
    assert payload[:8] == b"\x89PNG\r\n\x1a\n"
    width, height = struct.unpack(">II", payload[16:24])
    return width, height


def test_render_bev_empty_and_dense():
    empty = render_bev(np.zeros((0, 3), dtype=np.float32))
    assert _png_size(empty) == (256, 256)

    points = np.random.RandomState(0).uniform([0.0, -20.0, -1.0], [40.0, 20.0, 3.0], size=(5000, 3))
    dense = render_bev(points)
    assert _png_size(dense) == (256, 256)
    assert dense != empty


def test_teacher_payload_carries_three_views(tmp_path, monkeypatch):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"fake-jpeg")
    captured = {}

    def fake_post(url, payload, headers, timeout):
        captured["payload"] = payload
        return {"choices": [{"message": {"content": json.dumps({"weather": {"condition": "sunny",
                                                                           "illumination": "day"}})}}]}

    monkeypatch.setattr(teacher_module, "_post_json", fake_post)
    client = teacher_module.HTTPTeacherVLM("qwen2.5-vl-72b", "http://localhost:8000")
    cloud = np.random.RandomState(1).uniform([0.0, -10.0, -1.0], [30.0, 10.0, 3.0], size=(2000, 3)).astype(np.float32)

    client.label(str(image), VOCAB, lidar_points=cloud, radar_points=cloud)
    content = captured["payload"]["messages"][1]["content"]
    assert content[0]["type"] == "text"
    images = [part for part in content if part["type"] == "image_url"]
    assert len(images) == 3
    assert images[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert images[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "LiDAR BEV" in content[0]["text"]

    client.label(str(image), VOCAB)
    content = captured["payload"]["messages"][1]["content"]
    assert len([part for part in content if part["type"] == "image_url"]) == 1


def test_review_fields_match_eight_field_table():
    assert len(FIELDS) == 8
    assert FIELDS[0] == "condition"

    def record(condition):
        caption = {
            "weather": {"condition": condition[0], "illumination": condition[1]},
            "traffic_light": {"state": "green"},
            "traffic_sign": {"category": "none"},
            "key_participants": {"primary": "car"},
            "hazard_region": {"type": "none"},
            "forward_drivability": {"status": "free"},
            "lane_keeping": {"status": "centered"},
            "driving_advice": {"action": "go straight"},
        }
        flat = dict(caption)
        flat["condition"] = "%s/%s" % condition
        return flat

    automatic = [record(("sunny", "day")) for _ in range(1200)]
    reviewed = [record(("sunny", "day")) for _ in range(1200)]
    reviewed[0]["condition"] = "rainy/day"

    # 8 fields x 1200 samples = 9600 audited labels, as reported in Table S1
    result = correction_rate(automatic, reviewed, FIELDS)
    assert result["total"] == 9600
    assert result["corrected"] == 1
