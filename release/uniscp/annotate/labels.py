from .geometry3d import box3d_distance, box3d_in_path
from .lidar import cluster_boxes

DYNAMIC = {"car", "truck_bus", "pedestrian", "cyclist", "motorcyclist"}
HAZARD_CLASSES = {
    "construction", "parked_vehicle", "broken_vehicle", "pedestrian_crowd",
    "animal", "debris", "pothole", "water", "snow_ice", "vegetation",
    "barrier", "narrow_passage", "blind_corner", "intersection_conflict",
    "oncoming_traffic",
}


def visible_boxes(boxes, calib=None, config=None):
    output = []
    for box in boxes:
        if config is not None and box3d_distance(box) > config.max_range:
            continue
        output.append(box)
    return output


def participant_label(boxes, config):
    candidates = []
    for box in boxes:
        label = box.get("label")
        if label not in DYNAMIC:
            continue
        if not box3d_in_path(box, config.corridor_half_width, config.in_path_margin):
            continue
        candidates.append(box)
    if not candidates:
        return {"primary": "none", "present": False, "count": 0, "confidence": 1.0}
    candidates.sort(key=lambda box: (box3d_distance(box), str(box.get("label"))))
    nearest = candidates[0]
    return {
        "primary": nearest["label"],
        "present": True,
        "count": len(candidates),
        "distance": box3d_distance(nearest),
        "confidence": 1.0 if nearest.get("num_points", 999) >= config.cluster_min_points else 0.6,
    }


def drivability_label(free, boxes, config):
    clearance = float(free["clearance"])
    blockers = [box for box in boxes if box3d_in_path(box, config.corridor_half_width, config.in_path_margin)]
    nearest_blocker = min((box3d_distance(box) for box in blockers), default=None)
    if clearance < config.blocked_distance or (nearest_blocker is not None and nearest_blocker < config.blocked_distance):
        return "blocked"
    if free["free_width"] < 2 * config.corridor_half_width * 0.75:
        return "constrained"
    if clearance < config.constrained_distance:
        return "constrained"
    if clearance < config.slow_distance:
        return "slow"
    return "free"


def hazard_label(boxes, config):
    hazards = []
    for box in boxes:
        label = box.get("label")
        if label not in HAZARD_CLASSES:
            continue
        if not box3d_in_path(box, config.corridor_half_width, config.in_path_margin):
            continue
        hazards.append(box)
    if not hazards:
        crowd = [box for box in boxes if box.get("label") == "pedestrian" and box3d_in_path(box, config.corridor_half_width, config.in_path_margin)]
        if len(crowd) >= 3:
            return "pedestrian_crowd"
        return "none"
    hazards.sort(key=lambda box: (box3d_distance(box), str(box.get("label"))))
    return hazards[0]["label"]


def lane_keeping_label(offset, config):
    if offset is None:
        return "not_applicable"
    value = float(offset["offset"])
    if abs(value) <= config.lane_center_tolerance:
        return "centered"
    return "left_deviation" if value > 0 else "right_deviation"


def boxes_from_clusters(points, clusters, config):
    return cluster_boxes(points, clusters)


def boxes_from_annotations(annotations):
    boxes = []
    for item in annotations or []:
        if "center" not in item or "size" not in item:
            continue
        boxes.append({
            "center": [float(value) for value in item["center"]],
            "size": [float(value) for value in item["size"]],
            "yaw": float(item.get("yaw", 0.0)),
            "label": item.get("label", "none"),
            "num_points": int(item.get("num_points", 10)),
        })
    return boxes


def geometry_evidence(points, boxes, lane_points, config):
    from .lidar import free_space, lane_offset

    free = free_space(points, config)
    drivability = drivability_label(free, boxes, config)
    offset = lane_offset(lane_points)
    return {
        "boxes": boxes,
        "free_space": free,
        "drivability": drivability,
        "offset": offset,
        "lane_keeping": lane_keeping_label(offset, config),
        "participants": participant_label(boxes, config),
        "hazard": hazard_label(boxes, config),
    }
