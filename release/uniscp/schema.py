import numpy as np

from .vocab import FIELD_ACCURACY_FIELDS, VOCAB

SUBSETS = ("city", "rural", "campus")
SPLITS = ("train", "val", "test")
CAPTION_FIELDS = {
    "condition": ("weather", "illumination"),
    "traffic_light": ("traffic_light",),
    "traffic_sign": ("traffic_sign",),
    "key_participants": ("key_participants",),
    "hazard_region": ("hazard_region",),
    "forward_drivability": ("forward_drivability",),
    "lane_keeping": ("lane_keeping",),
    "driving_advice": ("driving_advice",),
}

CAPTION_PATHS = [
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


def validate_record(record, vocab=None, num_waypoints=8):
    vocab = vocab or VOCAB
    errors = []
    for key in ("sample_id", "subset", "sequence", "split", "frame_idx", "caption", "waypoints"):
        if key not in record:
            errors.append("missing key: %s" % key)
    if errors:
        return errors
    if record["subset"] not in SUBSETS:
        errors.append("bad subset: %s" % record["subset"])
    if record["split"] not in SPLITS:
        errors.append("bad split: %s" % record["split"])
    if not isinstance(record["frame_idx"], int) or record["frame_idx"] < 0:
        errors.append("bad frame_idx")
    points = np.asarray(record["waypoints"], dtype=float)
    available = record.get("waypoint_available")
    if available is not None:
        if len(available) != num_waypoints:
            errors.append("waypoint_available length must be %d" % num_waypoints)
        finite = points[np.asarray(available, dtype=bool)]
    else:
        finite = points
    if points.shape != (num_waypoints, 2):
        errors.append("bad waypoint shape: %s" % (points.shape,))
    elif finite.size and not np.all(np.isfinite(finite)):
        errors.append("non-finite waypoints")
    caption = record["caption"]
    if not isinstance(caption, dict):
        errors.append("caption must be a dict")
        return errors
    for top, sub, vocab_key in CAPTION_PATHS:
        node = caption.get(top)
        if not isinstance(node, dict) or sub not in node:
            errors.append("missing caption field: %s.%s" % (top, sub))
            continue
        if node[sub] not in vocab[vocab_key]:
            errors.append("value not in vocabulary: %s.%s=%r" % (top, sub, node[sub]))
    if not isinstance(caption.get("explanation", ""), str) or not caption.get("explanation", "").strip():
        errors.append("missing free-form explanation")
    return errors


def field_values(caption, field):
    if field == "condition":
        return (caption.get("weather", {}).get("condition"), caption.get("weather", {}).get("illumination"))
    return (caption.get(field, {}).get("state", caption.get(field, {}).get("category")),)


def iter_field_values(caption):
    values = {}
    for field in FIELD_ACCURACY_FIELDS:
        if field == "condition":
            values[field] = "%s/%s" % (
                caption.get("weather", {}).get("condition"),
                caption.get("weather", {}).get("illumination"),
            )
        elif field == "traffic_light":
            values[field] = caption.get("traffic_light", {}).get("state")
        elif field == "traffic_sign":
            values[field] = caption.get("traffic_sign", {}).get("category")
        elif field == "key_participants":
            values[field] = caption.get("key_participants", {}).get("primary")
        elif field == "hazard_region":
            values[field] = caption.get("hazard_region", {}).get("type")
        elif field == "forward_drivability":
            values[field] = caption.get("forward_drivability", {}).get("status")
        elif field == "lane_keeping":
            values[field] = caption.get("lane_keeping", {}).get("status")
        elif field == "driving_advice":
            values[field] = caption.get("driving_advice", {}).get("action")
    return values
