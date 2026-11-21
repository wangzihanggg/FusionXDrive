import re

from ..vocab import VOCAB, nearest_entry

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text):
    return _TOKEN_RE.findall(str(text).lower())


def normalize_text(text):
    return " ".join(tokenize(text))


def split_sentences(text):
    return [chunk.strip() for chunk in _SENT_RE.split(str(text).strip()) if chunk.strip()]


def canonicalize_caption(caption, vocab=None):
    vocab = vocab or VOCAB
    out = {
        "weather": {"condition": None, "illumination": None},
        "traffic_light": {"state": None},
        "traffic_sign": {"category": None},
        "key_participants": {"primary": None},
        "hazard_region": {"type": None},
        "forward_drivability": {"status": None},
        "lane_keeping": {"status": None},
        "driving_advice": {"action": None},
        "explanation": "",
    }
    paths = [
        ("weather", "condition", "weather"),
        ("weather", "illumination", "illumination"),
        ("traffic_light", "state", "traffic_light"),
        ("traffic_sign", "category", "traffic_sign"),
        ("key_participants", "primary", "participant"),
        ("hazard_region", "type", "hazard"),
        ("forward_drivability", "status", "drivability"),
        ("lane_keeping", "status", "lane_keeping"),
        ("driving_advice", "action", "suggestion"),
    ]
    for top, sub, key in paths:
        node = caption.get(top, {})
        value = node.get(sub) if isinstance(node, dict) else None
        out[top][sub] = nearest_entry(value, vocab[key])
    out["explanation"] = str(caption.get("explanation", "") or "")
    return out


def caption_to_text(caption):
    pieces = []
    weather = caption.get("weather", {})
    pieces.append("weather %s %s" % (weather.get("condition"), weather.get("illumination")))
    pieces.append("traffic light %s" % caption.get("traffic_light", {}).get("state"))
    pieces.append("traffic sign %s" % caption.get("traffic_sign", {}).get("category"))
    pieces.append("key participants %s" % caption.get("key_participants", {}).get("primary"))
    pieces.append("hazard region %s" % caption.get("hazard_region", {}).get("type"))
    pieces.append("forward drivability %s" % caption.get("forward_drivability", {}).get("status"))
    pieces.append("lane keeping %s" % caption.get("lane_keeping", {}).get("status"))
    pieces.append("driving advice %s" % caption.get("driving_advice", {}).get("action"))
    explanation = caption.get("explanation")
    if explanation:
        pieces.append(str(explanation))
    return " . ".join(piece for piece in pieces if piece)
