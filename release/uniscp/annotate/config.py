import json
from dataclasses import asdict, dataclass


@dataclass
class AnnotationConfig:
    corridor_half_width: float = 1.6
    max_range: float = 40.0
    blocked_distance: float = 8.0
    constrained_distance: float = 20.0
    slow_distance: float = 35.0
    lane_center_tolerance: float = 0.35
    cluster_voxel: float = 0.6
    cluster_min_points: int = 5
    box_min_depth: float = 0.5
    box_max_depth: float = 80.0
    min_points_in_box: int = 3
    obstacle_height_min: float = 0.15
    obstacle_height_max: float = 2.6
    in_path_margin: float = 1.2
    participant_merge_iou: float = 0.5
    default_weather: str = None
    default_illumination: str = None
    require_teacher: bool = True

    def to_dict(self):
        return asdict(self)


def load_config(path=None, **overrides):
    payload = {}
    if path:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    payload.update(overrides)
    known = {field for field in AnnotationConfig.__dataclass_fields__}
    unknown = set(payload) - known
    if unknown:
        raise ValueError("unknown annotation config keys: %s" % sorted(unknown))
    return AnnotationConfig(**payload)
