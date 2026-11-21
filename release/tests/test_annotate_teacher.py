import json

import pytest

from uniscp.annotate import teacher as teacher_module
from uniscp.annotate.teacher import (
    HTTPTeacherVLM,
    StubTeacher,
    build_prompt,
    normalize_teacher_labels,
    parse_teacher_response,
    prompt_hash,
)
from uniscp.vocab import VOCAB

VOCABULARY = {key: list(values) for key, values in VOCAB.items()}


def test_prompt_contains_vocab_and_json_constraint():
    system, user = build_prompt(VOCABULARY)
    assert "JSON" in system
    for value in VOCABULARY["weather"] + VOCABULARY["traffic_light"]:
        assert value in user
    assert len(prompt_hash(VOCABULARY)) == 64


def test_parse_plain_fenced_and_noisy_responses():
    payload = {"weather": {"condition": "sunny", "illumination": "day"}}
    assert parse_teacher_response(json.dumps(payload)) == payload
    assert parse_teacher_response("```json\n%s\n```" % json.dumps(payload)) == payload
    assert parse_teacher_response("here you go: %s thanks" % json.dumps(payload)) == payload
    with pytest.raises(ValueError):
        parse_teacher_response("no json here")
    with pytest.raises(ValueError):
        parse_teacher_response("")


def test_normalize_teacher_labels_maps_aliases():
    labels = normalize_teacher_labels({
        "weather": {"condition": "clear sky", "illumination": "dark"},
        "traffic_light": {"state": "green light"},
        "traffic_sign": {"category": "speed limit sign"},
        "explanation": " clear road ",
    }, VOCABULARY)
    assert labels["weather"] == {"condition": "sunny", "illumination": "night"}
    assert labels["traffic_light"]["state"] == "green"
    assert labels["traffic_sign"]["category"] == "speed_limit"
    assert labels["explanation"] == "clear road"


def test_normalize_handles_flat_values():
    labels = normalize_teacher_labels({"traffic_light": "red", "traffic_sign": "stop"}, VOCABULARY)
    assert labels["traffic_light"]["state"] == "red"
    assert labels["traffic_sign"]["category"] == "stop"


def test_stub_teacher_default_and_error():
    teacher = StubTeacher()
    labels = teacher.label("img.jpg", VOCABULARY)
    assert labels["weather"]["condition"] == "sunny"
    assert teacher.calls == ["img.jpg"]
    broken = StubTeacher(error=RuntimeError("boom"))
    with pytest.raises(RuntimeError):
        broken.label("img.jpg", VOCABULARY)


def test_stub_teacher_by_image():
    teacher = StubTeacher(by_image={"000001.jpg": {"weather": {"condition": "fog", "illumination": "night"}}})
    assert teacher.label("/data/000001.jpg", VOCABULARY)["weather"]["condition"] == "foggy"
    assert teacher.label("/data/other.jpg", VOCABULARY)["weather"]["condition"] == "sunny"


def test_http_teacher_payload_and_parsing(tmp_path, monkeypatch):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"fake-jpeg-bytes")
    captured = {}

    def fake_post(url, payload, headers, timeout):
        captured.update({"url": url, "payload": payload, "headers": headers, "timeout": timeout})
        return {"choices": [{"message": {"content": json.dumps({
            "weather": {"condition": "rain", "illumination": "night"},
            "traffic_light": {"state": "red"},
            "traffic_sign": {"category": "none"},
            "explanation": "wet road",
        })}}]}

    monkeypatch.setattr(teacher_module, "_post_json", fake_post)
    client = HTTPTeacherVLM("qwen2.5-vl-72b", "http://localhost:8000", api_key="secret")
    labels = client.label(str(image), VOCABULARY)
    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["payload"]["model"] == "qwen2.5-vl-72b"
    assert captured["payload"]["temperature"] == 0.0
    assert captured["headers"]["Authorization"] == "Bearer secret"
    image_part = captured["payload"]["messages"][1]["content"][1]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert labels["weather"] == {"condition": "rainy", "illumination": "night"}
    assert labels["traffic_light"]["state"] == "red"


def test_http_teacher_retries_then_succeeds(tmp_path, monkeypatch):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"x")
    calls = {"count": 0}

    def flaky(url, payload, headers, timeout):
        calls["count"] += 1
        if calls["count"] < 3:
            raise OSError("temporary")
        return {"choices": [{"message": {"content": "{\"weather\": {\"condition\": \"sunny\", \"illumination\": \"day\"}}"}}]}

    monkeypatch.setattr(teacher_module, "_post_json", flaky)
    client = HTTPTeacherVLM("m", "http://localhost:8000", retries=2)
    labels = client.label(str(image), VOCABULARY)
    assert calls["count"] == 3
    assert labels["weather"]["condition"] == "sunny"


def test_http_teacher_raises_after_retries(tmp_path, monkeypatch):
    image = tmp_path / "frame.jpg"
    image.write_bytes(b"x")

    def always_fail(url, payload, headers, timeout):
        raise OSError("down")

    monkeypatch.setattr(teacher_module, "_post_json", always_fail)
    client = HTTPTeacherVLM("m", "http://localhost:8000", retries=1)
    with pytest.raises(RuntimeError):
        client.label(str(image), VOCABULARY)
