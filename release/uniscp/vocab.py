import difflib
import json
import re

WEATHER = ["sunny", "cloudy", "rainy", "foggy", "snowy"]
ILLUMINATION = ["day", "dusk", "night", "dawn"]
TRAFFIC_LIGHT = ["absent", "red", "yellow", "green", "flashing"]
TRAFFIC_SIGN = [
    "none", "speed_limit", "stop", "yield", "no_entry", "no_parking", "warning",
    "construction", "school_zone", "pedestrian_crossing", "signal_ahead",
    "lane_merge", "one_way", "height_limit",
]
PARTICIPANT = ["none", "car", "truck_bus", "pedestrian", "cyclist", "motorcyclist"]
HAZARD = [
    "none", "construction", "parked_vehicle", "broken_vehicle", "pedestrian_crowd",
    "animal", "debris", "pothole", "water", "snow_ice", "vegetation",
    "barrier", "narrow_passage", "blind_corner", "intersection_conflict",
    "oncoming_traffic",
]
DRIVABILITY = ["free", "slow", "constrained", "blocked", "unknown"]
LANE_KEEPING = ["centered", "left_deviation", "right_deviation", "not_applicable"]
SUGGESTION = ["go straight", "slow down", "stop", "turn left", "turn right"]

VOCAB = {
    "weather": WEATHER,
    "illumination": ILLUMINATION,
    "traffic_light": TRAFFIC_LIGHT,
    "traffic_sign": TRAFFIC_SIGN,
    "participant": PARTICIPANT,
    "hazard": HAZARD,
    "drivability": DRIVABILITY,
    "lane_keeping": LANE_KEEPING,
    "suggestion": SUGGESTION,
}

FIELD_ACCURACY_FIELDS = [
    "condition",
    "traffic_light",
    "traffic_sign",
    "key_participants",
    "hazard_region",
    "forward_drivability",
    "lane_keeping",
    "driving_advice",
]

SYNONYMS = {
    "sunny": ["clear", "clear sky", "sunshine", "bright", "fair"],
    "cloudy": ["overcast", "clouds", "cloud cover", "gloomy"],
    "rainy": ["rain", "raining", "wet", "drizzle", "showers"],
    "foggy": ["fog", "mist", "misty", "haze", "hazy"],
    "snowy": ["snow", "snowing", "sleet", "icy"],
    "day": ["daytime", "daylight", "noon", "morning", "afternoon"],
    "dusk": ["twilight", "sunset", "evening"],
    "night": ["nighttime", "dark", "midnight", "low light", "low illumination"],
    "dawn": ["sunrise", "daybreak"],
    "absent": ["none", "no", "no light", "not present", "no traffic light"],
    "red": ["red light", "stop light", "red signal"],
    "yellow": ["amber", "yellow light"],
    "green": ["green light", "go light"],
    "flashing": ["flashing yellow", "blinking", "flash"],
    "speed_limit": ["speed limit sign", "speed sign", "limit sign"],
    "stop": ["stop sign", "halt", "full stop", "brake to stop", "stop the vehicle"],
    "yield": ["give way", "yield sign"],
    "no_entry": ["do not enter", "no entry sign"],
    "no_parking": ["no stopping", "parking prohibited"],
    "warning": ["warning sign", "caution sign"],
    "construction": ["roadwork", "road work", "work zone", "construction zone"],
    "school_zone": ["school area", "school crossing"],
    "pedestrian_crossing": ["crosswalk", "zebra crossing", "pedestrian crossing"],
    "signal_ahead": ["traffic signal ahead", "traffic light ahead"],
    "lane_merge": ["merge", "merging lane", "lane merge"],
    "one_way": ["one way", "single direction"],
    "height_limit": ["clearance", "height restriction"],
    "none": ["nothing", "no hazard", "no object", "no sign", "no participant"],
    "car": ["sedan", "vehicle", "automobile", "van", "suv", "car ahead"],
    "truck_bus": ["truck", "bus", "lorry", "large vehicle", "hgv"],
    "pedestrian": ["person", "people", "walker", "pedestrians"],
    "cyclist": ["bicycle", "bike", "rider", "bicyclist"],
    "motorcyclist": ["motorcycle", "motorbike", "scooter"],
    "parked_vehicle": ["parked car", "parked cars", "stopped vehicle"],
    "broken_vehicle": ["disabled vehicle", "breakdown", "stalled car"],
    "pedestrian_crowd": ["crowd", "group of people", "pedestrians"],
    "animal": ["dog", "cat", "cattle", "wildlife"],
    "debris": ["rubble", "obstacle", "fallen object"],
    "pothole": ["potholes", "road damage", "hole"],
    "water": ["flood", "puddle", "standing water", "waterlogging"],
    "snow_ice": ["ice", "snow", "slush", "slippery"],
    "vegetation": ["tree", "bush", "branch", "overgrowth"],
    "barrier": ["cone", "traffic cone", "fence", "barricade", "roadblock"],
    "narrow_passage": ["narrow road", "narrow lane", "squeeze"],
    "blind_corner": ["blind spot", "occluded corner", "hidden curve"],
    "intersection_conflict": ["junction", "crossing traffic", "intersection"],
    "oncoming_traffic": ["oncoming vehicle", "opposite traffic", "head-on traffic"],
    "free": ["clear", "open", "passable", "unobstructed"],
    "slow": ["sluggish", "congested", "heavy traffic"],
    "constrained": ["tight", "limited", "restricted width"],
    "blocked": ["obstructed", "impassable", "closed"],
    "centered": ["center", "centred", "in lane", "lane center", "middle"],
    "left_deviation": ["drift left", "left drift", "offset left"],
    "right_deviation": ["drift right", "right drift", "offset right"],
    "not_applicable": ["n/a", "na", "none applicable", "no lane"],
    "go straight": ["straight", "proceed straight", "continue straight", "go ahead", "keep straight"],
    "slow down": ["decelerate", "reduce speed", "brake gently", "slow"],
    "turn left": ["left turn", "make a left", "turn to the left"],
    "turn right": ["right turn", "make a right", "turn to the right"],
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN_RE.findall(str(text).lower())


def canonical_text(text):
    return " ".join(tokenize(text))


def synonyms_index():
    index = {}
    for canonical, aliases in SYNONYMS.items():
        index[(canonical,)] = canonical
        for alias in aliases:
            index[tuple(tokenize(alias))] = canonical
    return index


_INDEX = synonyms_index()


def nearest_entry(value, vocabulary):
    if value is None:
        return None
    raw = canonical_text(value)
    if raw in vocabulary:
        return raw
    alias = _INDEX.get(tuple(raw.split()))
    if alias is not None and alias in vocabulary:
        return alias
    best, best_score = None, -1.0
    for entry in vocabulary:
        score = difflib.SequenceMatcher(None, raw, entry).ratio()
        if score > best_score:
            best, best_score = entry, score
    return best


def exact_or_alias(value, vocabulary):
    if value is None:
        return None
    raw = canonical_text(value)
    if raw in vocabulary:
        return raw
    alias = _INDEX.get(tuple(raw.split()))
    if alias in vocabulary:
        return alias
    return None


def load_vocab(path=None):
    if path is None:
        return {k: list(v) for k, v in VOCAB.items()}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    missing = set(VOCAB) - set(data)
    if missing:
        raise ValueError("vocab file missing keys: %s" % sorted(missing))
    return {k: list(data[k]) for k in VOCAB}


def build_prompt_schema():
    return {
        "weather": {"condition": WEATHER, "illumination": ILLUMINATION},
        "traffic_light": {"state": TRAFFIC_LIGHT},
        "traffic_sign": {"category": TRAFFIC_SIGN},
        "key_participants": {"primary": PARTICIPANT},
        "hazard_region": {"type": HAZARD},
        "forward_drivability": {"status": DRIVABILITY},
        "lane_keeping": {"status": LANE_KEEPING},
        "driving_advice": {"action": SUGGESTION},
    }
