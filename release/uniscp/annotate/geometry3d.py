import numpy as np


def project_points(points_ego, calib):
    points = np.asarray(points_ego, dtype=float).reshape(-1, 3)
    T = calib["T_cam_ego"]
    homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    camera = homogeneous @ T.T
    depth = camera[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = camera[:, :3] @ calib["K"].T
        uv = uv[:, :2] / uv[:, 2:3]
    valid = depth > 1e-3
    return uv, depth, valid


def box3d_corners(box):
    center = np.asarray(box["center"], dtype=float)
    length, width, height = [float(value) for value in box["size"]]
    yaw = float(box.get("yaw", 0.0))
    x = np.array([1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0]) * length / 2.0
    y = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0]) * width / 2.0
    z = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]) * height / 2.0
    rotation = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    corners = np.stack([x, y, z], axis=1) @ rotation.T + center
    return corners


def box3d_bbox(box, calib, min_depth=0.5):
    corners = box3d_corners(box)
    uv, depth, valid = project_points(corners, calib)
    if not np.all(valid) or np.min(depth) < min_depth:
        return None
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def box3d_distance(box):
    return float(np.linalg.norm(np.asarray(box["center"], dtype=float)[:2]))


def box3d_in_path(box, half_width, margin=0.0):
    center = np.asarray(box["center"], dtype=float)
    width = float(box["size"][1])
    return abs(center[1]) <= half_width + width / 2.0 + margin and center[0] > 0.0


def iou_2d(box_a, box_b):
    a = np.asarray(box_a, dtype=float)
    b = np.asarray(box_b, dtype=float)
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def points_in_bbox(uv, depth, bbox, valid, min_depth=0.5, max_depth=80.0):
    mask = valid.copy()
    mask &= depth >= min_depth
    mask &= depth <= max_depth
    mask &= uv[:, 0] >= bbox[0]
    mask &= uv[:, 0] <= bbox[2]
    mask &= uv[:, 1] >= bbox[1]
    mask &= uv[:, 1] <= bbox[3]
    return mask


def box3d_from_points(points, label, yaw=0.0):
    points = np.asarray(points, dtype=float)
    if len(points) < 3:
        return None
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    size = maximum - minimum
    center = (minimum + maximum) / 2.0
    return {
        "center": [float(center[0]), float(center[1]), float(center[2])],
        "size": [float(size[0]), float(size[1]), float(size[2])],
        "yaw": float(yaw),
        "label": label,
    }
