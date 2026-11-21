import numpy as np
import pytest

from uniscp.annotate.geometry3d import (
    box3d_bbox,
    box3d_corners,
    box3d_from_points,
    box3d_in_path,
    iou_2d,
    points_in_bbox,
    project_points,
)

CALIB = {
    "K": np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
    "T_cam_ego": np.array([[0.0, -1.0, 0.0, 0.0],
                           [0.0, 0.0, -1.0, 0.0],
                           [1.0, 0.0, 0.0, 0.0],
                           [0.0, 0.0, 0.0, 1.0]]),
    "width": 640,
    "height": 480,
}


def test_projection_center_and_side():
    uv, depth, valid = project_points([[10.0, 0.0, 0.0], [10.0, 2.0, 0.0]], CALIB)
    assert valid.all()
    assert np.allclose(uv[0], [320.0, 240.0])
    assert uv[1][0] < 320.0
    assert np.allclose(depth, [10.0, 10.0])


def test_projection_rejects_points_behind_camera():
    uv, depth, valid = project_points([[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0]], CALIB)
    assert not valid[0]
    assert valid[1]
    assert depth[0] < 0


def test_box_corners_and_bbox():
    box = {"center": [12.0, 0.0, 0.8], "size": [4.0, 2.0, 1.6], "yaw": 0.0, "label": "car"}
    corners = box3d_corners(box)
    assert corners.shape == (8, 3)
    assert np.allclose(corners[:, 2].min(), 0.0)
    assert np.allclose(corners[:, 2].max(), 1.6)
    bbox = box3d_bbox(box, CALIB)
    assert bbox is not None
    assert bbox[0] < 320.0 < bbox[2]
    assert bbox[1] <= 240.0 <= bbox[3]


def test_bbox_none_when_behind_camera():
    box = {"center": [-10.0, 0.0, 0.8], "size": [4.0, 2.0, 1.6], "yaw": 0.0, "label": "car"}
    assert box3d_bbox(box, CALIB) is None


def test_iou_2d():
    assert iou_2d([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert iou_2d([0, 0, 10, 10], [10, 10, 20, 20]) == pytest.approx(0.0)
    assert iou_2d([0, 0, 10, 10], [5, 5, 15, 15]) == pytest.approx(25.0 / 175.0)


def test_points_in_bbox_selects_inside_only():
    points = np.array([[10.0, 0.0, 0.0], [10.0, 3.0, 0.0], [-5.0, 0.0, 0.0]])
    uv, depth, valid = project_points(points, CALIB)
    bbox = [260.0, 200.0, 380.0, 280.0]
    mask = points_in_bbox(uv, depth, bbox, valid)
    assert mask.tolist() == [True, False, False]


def test_box_from_points():
    points = np.array([[9.0, -1.0, 0.0], [13.0, 1.0, 0.0], [9.0, 1.0, 1.5], [13.0, -1.0, 1.5]])
    box = box3d_from_points(points, "car")
    assert box["center"] == pytest.approx([11.0, 0.0, 0.75])
    assert box["size"] == pytest.approx([4.0, 2.0, 1.5])
    assert box3d_from_points(points[:2], "car") is None


def test_box_in_path():
    box = {"center": [10.0, 0.5, 0.8], "size": [4.0, 2.0, 1.6]}
    assert box3d_in_path(box, 1.6, 0.0)
    far = {"center": [10.0, 6.0, 0.8], "size": [4.0, 2.0, 1.6]}
    assert not box3d_in_path(far, 1.6, 0.0)
    behind = {"center": [-10.0, 0.0, 0.8], "size": [4.0, 2.0, 1.6]}
    assert not box3d_in_path(behind, 1.6, 0.0)
