import collections

import numpy as np


def _find(parent, node):
    while parent[node] != node:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


def _union(parent, a, b):
    root_a, root_b = _find(parent, a), _find(parent, b)
    if root_a != root_b:
        parent[max(root_a, root_b)] = min(root_a, root_b)


def voxel_clusters(points, voxel=0.6, min_points=5):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        return []
    cells = np.floor(points / float(voxel)).astype(np.int64)
    unique_cells, inverse = np.unique(cells, axis=0, return_inverse=True)
    lookup = {tuple(cell): index for index, cell in enumerate(unique_cells)}
    parent = list(range(len(unique_cells)))
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1) if (dx, dy, dz) != (0, 0, 0)]
    for index, cell in enumerate(unique_cells):
        cell_key = tuple(cell)
        for dx, dy, dz in offsets:
            neighbour = lookup.get((cell_key[0] + dx, cell_key[1] + dy, cell_key[2] + dz))
            if neighbour is not None and neighbour > index:
                _union(parent, index, neighbour)
    groups = collections.defaultdict(list)
    for point_index, cell_index in enumerate(inverse):
        groups[_find(parent, int(cell_index))].append(point_index)
    clusters = [np.asarray(indices, dtype=int) for indices in groups.values() if len(indices) >= min_points]
    clusters.sort(key=lambda indices: (-len(indices), int(indices.min())))
    return clusters


def cluster_summary(points, indices):
    subset = np.asarray(points, dtype=float)[indices]
    minimum = subset.min(axis=0)
    maximum = subset.max(axis=0)
    extent = maximum - minimum
    return {
        "centroid": (minimum + maximum) / 2.0,
        "extent": extent,
        "size": (float(extent[0]), float(extent[1]), float(extent[2])),
        "num_points": int(len(subset)),
        "min": minimum,
        "max": maximum,
    }


def classify_extent(size):
    length, width, height = size
    if height < 0.3 or length > 25.0 or width > 8.0:
        return None
    if length >= 6.0 or height >= 3.0:
        return "truck_bus"
    if height <= 1.9 and length <= 1.2 and width <= 1.1:
        return "pedestrian"
    if length <= 2.2 and width <= 0.9 and height <= 1.6:
        return "cyclist"
    if 1.2 <= length <= 5.0 and 1.2 <= width <= 2.2 and 0.8 <= height <= 2.2:
        return "car"
    if length <= 2.4 and width <= 1.1 and height <= 1.9:
        return "motorcyclist"
    return None


def cluster_boxes(points, clusters):
    boxes = []
    for indices in clusters:
        summary = cluster_summary(points, indices)
        label = classify_extent(summary["size"])
        if label is None:
            continue
        boxes.append({
            "center": [float(value) for value in summary["centroid"]],
            "size": [float(value) for value in summary["size"]],
            "yaw": 0.0,
            "label": label,
            "num_points": summary["num_points"],
        })
    return boxes


def free_space(points, config):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(points) == 0:
        return {"clearance": float(config.max_range), "occupancy": 0.0, "free_width": 2 * config.corridor_half_width}
    mask = (
        (np.abs(points[:, 1]) <= config.corridor_half_width)
        & (points[:, 2] >= config.obstacle_height_min)
        & (points[:, 2] <= config.obstacle_height_max)
        & (points[:, 0] >= 0.0)
        & (points[:, 0] <= config.max_range)
    )
    corridor = points[mask]
    if len(corridor) == 0:
        return {"clearance": float(config.max_range), "occupancy": 0.0, "free_width": 2 * config.corridor_half_width}
    clearance = float(np.min(corridor[:, 0]))
    bins = np.floor(corridor[:, 0] / 1.0).astype(int)
    occupancy = float(len(np.unique(bins)) / max(int(np.ceil(min(config.constrained_distance, config.max_range))), 1))
    nearby = corridor[corridor[:, 0] <= min(15.0, config.max_range)]
    left = nearby[nearby[:, 1] > 0][:, 1]
    right = nearby[nearby[:, 1] < 0][:, 1]
    if len(left) and len(right):
        width = float(np.min(left) - np.max(right))
    else:
        width = 2 * config.corridor_half_width
    return {"clearance": clearance, "occupancy": occupancy, "free_width": max(width, 0.0)}


def lane_offset(lane_points):
    if not lane_points:
        return None
    left = np.asarray(lane_points.get("left") or [], dtype=float).reshape(-1, 2)
    right = np.asarray(lane_points.get("right") or [], dtype=float).reshape(-1, 2)
    if len(left) < 2 or len(right) < 2:
        return None
    def fit(points):
        points = points[(points[:, 0] >= 0.0) & (points[:, 0] <= 20.0)]
        if len(points) < 2:
            return None
        return np.polyfit(points[:, 0], points[:, 1], 1)
    left_fit, right_fit = fit(left), fit(right)
    if left_fit is None or right_fit is None:
        return None
    offset = float((left_fit[1] + right_fit[1]) / 2.0)
    slope = float((left_fit[0] + right_fit[0]) / 2.0)
    return {"offset": offset, "heading_error": float(np.arctan(slope))}
