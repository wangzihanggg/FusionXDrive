import base64
import hashlib
import json
import os
import urllib.request

from ..vocab import nearest_entry
from .bev import bev_data_uri

PROMPT_VERSION = "uniscp-teacher-v2"


def build_prompt(vocab):
    schema = {
        "weather": {"condition": vocab["weather"], "illumination": vocab["illumination"]},
        "traffic_light": {"state": vocab["traffic_light"]},
        "traffic_sign": {"category": vocab["traffic_sign"]},
        "explanation": "one short sentence explaining the driving decision",
    }
    system = (
        "You annotate driving scenes from aligned multimodal observations of a single "
        "timestamp: a front-facing camera image, a bird's-eye view of the LiDAR point "
        "cloud, and a bird's-eye view of the 4D radar point cloud. "
        "Answer with a single JSON object and nothing else. "
        "Every closed-set value must be copied verbatim from the allowed list."
    )
    user = (
        "The bird's-eye views place the ego vehicle at the bottom centre; +x points "
        "forward and +y to the left, and the canvas covers 40 m x 40 m. "
        "A view is omitted when the corresponding sensor return is unavailable for this "
        "frame, in which case rely on the views that are present.\n"
        "Allowed values and response schema:\n%s\nReturn JSON only."
    ) % json.dumps(schema, indent=2, sort_keys=True)
    return system, user


def prompt_hash(vocab):
    system, user = build_prompt(vocab)
    return hashlib.sha256(("%s\n%s\n%s" % (PROMPT_VERSION, system, user)).encode("utf-8")).hexdigest()


def parse_teacher_response(text):
    if not isinstance(text, str):
        raise ValueError("teacher response must be text")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in teacher response")
    payload = json.loads(cleaned[start:end + 1])
    if not isinstance(payload, dict):
        raise ValueError("teacher response must be a JSON object")
    return payload


def normalize_teacher_labels(payload, vocab):
    weather = payload.get("weather") or {}
    if not isinstance(weather, dict):
        weather = {}
    sign = payload.get("traffic_sign") or {}
    light = payload.get("traffic_light") or {}
    labels = {
        "weather": {
            "condition": nearest_entry(weather.get("condition"), vocab["weather"]),
            "illumination": nearest_entry(weather.get("illumination"), vocab["illumination"]),
        },
        "traffic_light": {"state": nearest_entry(light.get("state") if isinstance(light, dict) else light,
                                                 vocab["traffic_light"])},
        "traffic_sign": {"category": nearest_entry(sign.get("category") if isinstance(sign, dict) else sign,
                                                   vocab["traffic_sign"])},
        "explanation": str(payload.get("explanation", "") or "").strip(),
    }
    return labels


class StubTeacher:
    def __init__(self, labels=None, by_image=None, error=None):
        self.labels = labels
        self.by_image = by_image or {}
        self.error = error
        self.calls = []

    def label(self, image_path, vocab, lidar_points=None, radar_points=None):
        self.calls.append(image_path)
        if self.error is not None:
            raise self.error
        key = os.path.basename(image_path) if image_path else ""
        payload = self.by_image.get(key, self.labels)
        if payload is None:
            payload = {
                "weather": {"condition": "sunny", "illumination": "day"},
                "traffic_light": {"state": "absent"},
                "traffic_sign": {"category": "none"},
                "explanation": "the lane ahead is clear",
            }
        return normalize_teacher_labels(payload, vocab)


def _post_json(url, payload, headers, timeout):
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class HTTPTeacherVLM:
    def __init__(self, model, endpoint, api_key=None, timeout=120, retries=2, temperature=0.0, seed=0):
        self.model = model
        self.endpoint = endpoint.rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint = self.endpoint + "/v1/chat/completions"
        self.api_key = api_key or os.environ.get("UNISCP_TEACHER_API_KEY")
        self.timeout = timeout
        self.retries = retries
        self.temperature = temperature
        self.seed = seed

    def _image_data_uri(self, image_path):
        with open(image_path, "rb") as handle:
            encoded = base64.b64encode(handle.read()).decode("ascii")
        return "data:image/jpeg;base64,%s" % encoded

    def _payload(self, image_path, vocab, lidar_points=None, radar_points=None):
        system, user = build_prompt(vocab)
        views = ["front camera"]
        images = [self._image_data_uri(image_path)]
        if lidar_points is not None:
            views.append("LiDAR BEV")
            images.append(bev_data_uri(lidar_points))
        if radar_points is not None:
            views.append("4D radar BEV")
            images.append(bev_data_uri(radar_points))
        content = [{"type": "text", "text": user + "\nImages, in order: %s." % ", ".join(views)}]
        content.extend({"type": "image_url", "image_url": {"url": uri}} for uri in images)
        return {
            "model": self.model,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer %s" % self.api_key
        return headers

    def raw_label(self, image_path, vocab, lidar_points=None, radar_points=None):
        payload = self._payload(image_path, vocab, lidar_points=lidar_points, radar_points=radar_points)
        last_error = None
        for _ in range(self.retries + 1):
            try:
                response = _post_json(self.endpoint, payload, self._headers(), self.timeout)
                message = response["choices"][0]["message"]["content"]
                if isinstance(message, list):
                    message = "".join(part.get("text", "") for part in message if isinstance(part, dict))
                return parse_teacher_response(message)
            except Exception as error:
                last_error = error
        raise RuntimeError("teacher request failed: %s" % last_error)

    def label(self, image_path, vocab, lidar_points=None, radar_points=None):
        raw = self.raw_label(image_path, vocab, lidar_points=lidar_points, radar_points=radar_points)
        return normalize_teacher_labels(raw, vocab)
