import numpy as np
import pytest

from uniscp.annotate.lidar import (
    classify_extent,
    cluster_boxes,
    cluster_summary,
    free_space,
    lane_offset,
    voxel_clusters,
)


class Config:
    corridor_half_width = 1.6
    max_range = 40.0
    obstacle_height_min = 0.15
    obstacle_height_max = 2.6
    constrained_distance = 20.0
    cluster_voxel = 0.6
    cluster_min_points = 3


def _blob(center, size, step=0.4):
    center = np.asarray(center, dtype=float)
    size = np.asarray(size, dtype=float)
    axis = [np.arange(-size[index] / 2.0, size[index] / 2.0 + 1e-9, step) for index in range(3)]
    grid = np.stack(np.meshgrid(*axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid + center


def test_voxel_clusters_separates_blobs():
    points = np.vstack([_blob([10.0, 0.0, 0.5], [4.0, 2.0, 1.5]),
                        _blob([25.0, 5.0, 0.5], [1.0, 1.0, 1.5])])
    clusters = voxel_clusters(points, voxel=0.6, min_points=3)
    assert len(clusters) == 2
    assert len(clusters[0]) > len(clusters[1])
    repeated = voxel_clusters(points, voxel=0.6, min_points=3)
    assert [indices.tolist() for indices in clusters] == [indices.tolist() for indices in repeated]


def test_voxel_clusters_filters_small_groups():
    points = np.vstack([_blob([10.0, 0.0, 0.5], [4.0, 2.0, 1.5]), [[30.0, 30.0, 0.5]]])
    clusters = voxel_clusters(points, voxel=0.6, min_points=3)
    assert len(clusters) == 1


def test_cluster_summary_and_box_classification():
    points = _blob([10.0, 0.0, 0.75], [4.0, 2.0, 1.5])
    summary = cluster_summary(points, np.arange(len(points)))
    box = cluster_boxes(points, [np.arange(len(points))])[0]
    assert box["label"] == "car"
    assert box["size"][0] == pytest.approx(summary["extent"][0])
    assert box["num_points"] == len(points)


def test_classify_extent():
    assert classify_extent((10.0, 2.5, 3.2)) == "truck_bus"
    assert classify_extent((4.0, 2.0, 1.5)) == "car"
    assert classify_extent((0.6, 0.6, 1.7)) == "pedestrian"
    assert classify_extent((1.8, 0.7, 1.3)) == "cyclist"
    assert classify_extent((2.6, 1.5, 2.5)) is None
    assert classify_extent((40.0, 10.0, 0.0)) is None


def test_free_space_clearance_and_width():
    wall = np.stack([np.full(41, 10.0), np.linspace(-2.0, 2.0, 41), np.full(41, 0.5)], axis=1)
    report = free_space(wall, Config)
    assert report["clearance"] == pytest.approx(10.0)
    assert report["free_width"] == pytest.approx(0.2, abs=0.11)
    assert 0.0 < report["occupancy"] <= 1.0


def test_free_space_without_obstacles():
    report = free_space(np.zeros((0, 3)), Config)
    assert report["clearance"] == pytest.approx(40.0)
    assert report["free_width"] == pytest.approx(3.2)


def test_free_space_ignores_points_behind_and_outside():
    points = np.array([[-5.0, 0.0, 0.5], [10.0, 20.0, 0.5], [10.0, 0.0, 5.0]])
    report = free_space(points, Config)
    assert report["clearance"] == pytest.approx(40.0)


def test_lane_offset_centered_and_shifted():
    left = [[0.0, 1.75], [10.0, 1.75]]
    right = [[0.0, -1.75], [10.0, -1.75]]
    assert lane_offset({"left": left, "right": right})["offset"] == pytest.approx(0.0)
    shifted = lane_offset({"left": [[0.0, 2.25], [10.0, 2.25]], "right": [[0.0, -1.25], [10.0, -1.25]]})
    assert shifted["offset"] == pytest.approx(0.5)
    curved = lane_offset({"left": [[0.0, 1.75], [10.0, 2.75]], "right": [[0.0, -1.75], [10.0, -0.75]]})
    assert curved["heading_error"] == pytest.approx(np.arctan(0.1))


def test_lane_offset_missing_geometry():
    assert lane_offset(None) is None
    assert lane_offset({}) is None
    assert lane_offset({"left": [[0.0, 1.0]], "right": [[0.0, -1.0]]}) is None
