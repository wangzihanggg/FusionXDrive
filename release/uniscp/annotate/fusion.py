from ..vocab import VOCAB
from .actions import explanation_template
from .config import AnnotationConfig

APPEARANCE_PRIORITY = {
    "weather": ("dataset_annotation", "teacher_vlm", "config_default"),
    "illumination": ("dataset_annotation", "teacher_vlm", "config_default"),
    "traffic_light": ("dataset_annotation", "teacher_vlm", "schema_default"),
    "traffic_sign": ("dataset_annotation", "teacher_vlm", "open_vocab_grounding", "schema_default"),
    "explanation": ("dataset_annotation", "teacher_vlm", "template"),
}

BOX_SOURCES = ("dataset_annotation", "open_vocab_grounding", "lidar_clustering")
INFORMATIVE_SOURCES = {"dataset_annotation", "teacher_vlm", "open_vocab_grounding",
                       "trajectory_supervision"}


def _get(payload, path):
    node = payload
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _usable(value):
    return value is not None and not (isinstance(value, str) and not value.strip())


def _first(candidates, provenance, name, disagreements, preferred):
    for value, source in candidates:
        if not _usable(value) or source not in preferred:
            continue
        provenance[name] = source
        for other_value, other_source in candidates:
            if other_source == source or not _usable(other_value) or other_value == value:
                continue
            if other_source in preferred and other_source in INFORMATIVE_SOURCES and source in INFORMATIVE_SOURCES:
                disagreements.append({"field": name, "chosen": value, "chosen_source": source,
                                      "other": other_value, "other_source": other_source})
        return value
    return None


def fuse_caption(geometry, teacher=None, dataset=None, grounding=None, action=None,
                 explanation=None, vocab=None, config=None):
    vocab = vocab or VOCAB
    config = config or AnnotationConfig()
    teacher = teacher or {}
    dataset = dataset or {}
    grounding = grounding or {}
    provenance, disagreements = {}, []

    weather = _first([
        (_get(dataset, "weather.condition"), "dataset_annotation"),
        (_get(teacher, "weather.condition"), "teacher_vlm"),
        (config.default_weather, "config_default"),
    ], provenance, "weather", disagreements, APPEARANCE_PRIORITY["weather"])
    illumination = _first([
        (_get(dataset, "weather.illumination"), "dataset_annotation"),
        (_get(teacher, "weather.illumination"), "teacher_vlm"),
        (config.default_illumination, "config_default"),
    ], provenance, "illumination", disagreements, APPEARANCE_PRIORITY["illumination"])
    if weather is None or illumination is None:
        raise ValueError("weather/illumination need a teacher label, dataset annotation or config default")

    light = _first([
        (_get(dataset, "traffic_light.state"), "dataset_annotation"),
        (_get(teacher, "traffic_light.state"), "teacher_vlm"),
        ("absent", "schema_default"),
    ], provenance, "traffic_light", disagreements, APPEARANCE_PRIORITY["traffic_light"])

    sign = _first([
        (_get(dataset, "traffic_sign.category"), "dataset_annotation"),
        (_get(teacher, "traffic_sign.category"), "teacher_vlm"),
        (grounding.get("traffic_sign"), "open_vocab_grounding"),
        ("none", "schema_default"),
    ], provenance, "traffic_sign", disagreements, APPEARANCE_PRIORITY["traffic_sign"])

    boxes_source = geometry.get("boxes_source")
    if boxes_source not in BOX_SOURCES:
        boxes_source = "lidar_geometry"
    participants = geometry.get("participants", {}).get("primary", "none")
    provenance["key_participants"] = boxes_source
    hazard = geometry.get("hazard") or "none"
    provenance["hazard_region"] = boxes_source
    drivability = geometry["drivability"]
    provenance["forward_drivability"] = "lidar_geometry"
    lane_keeping = geometry["lane_keeping"]
    provenance["lane_keeping"] = "lidar_geometry"

    # Paper Section 4.1: driving suggestions are supervised from future ego
    # trajectories (K-means over the training split).  A source-dataset advice label is
    # only used when no trajectory label could be derived for the frame.
    advice = _first([
        (action, "trajectory_supervision"),
        (_get(dataset, "driving_advice.action"), "dataset_annotation"),
    ], provenance, "driving_advice", disagreements, ("trajectory_supervision", "dataset_annotation"))
    if advice is None:
        raise ValueError("driving_advice needs an action label")

    text = _first([
        (_get(dataset, "explanation"), "dataset_annotation"),
        (teacher.get("explanation"), "teacher_vlm"),
        (explanation, "template"),
        (explanation_template(advice, hazard, drivability, participants), "template"),
    ], provenance, "explanation", disagreements, APPEARANCE_PRIORITY["explanation"])

    caption = {
        "weather": {"condition": weather, "illumination": illumination},
        "traffic_light": {"state": light},
        "traffic_sign": {"category": sign},
        "key_participants": {"primary": participants},
        "hazard_region": {"type": hazard},
        "forward_drivability": {"status": drivability},
        "lane_keeping": {"status": lane_keeping},
        "driving_advice": {"action": advice},
        "explanation": text,
    }
    return caption, provenance, disagreements
