import math

import numpy as np
import pytest

from uniscp.geometry import (
    PoseTrack,
    ego_points,
    ned_yaw_to_heading,
    quat_to_yaw,
    world_points,
    wrap_angle,
)


def test_identity_quaternion_yaw_is_zero():
    assert quat_to_yaw(1.0, 0.0, 0.0, 0.0) == pytest.approx(0.0)


def test_yaw_quaternion_matches_rotation():
    half = math.pi / 4.0
    yaw = quat_to_yaw(math.cos(half), 0.0, 0.0, math.sin(half))
    assert yaw == pytest.approx(math.pi / 2.0, abs=1e-9)


def test_ned_yaw_to_heading():
    assert ned_yaw_to_heading(0.0) == pytest.approx(math.pi / 2.0)
    assert ned_yaw_to_heading(math.pi / 2.0) == pytest.approx(0.0)


def test_ego_points_translation_only():
    points = ego_points([[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0], 0.0)
    assert np.allclose(points, [[0.0, 0.0], [2.0, 2.0]])


def test_ego_points_rotation():
    points = ego_points([[0.0, 1.0]], [0.0, 0.0], math.pi / 2.0)
    assert np.allclose(points, [[1.0, 0.0]], atol=1e-9)


def test_ego_world_roundtrip():
    world = np.array([[3.0, -2.0], [7.0, 5.0]])
    ego = ego_points(world, [1.0, 1.0], 0.7)
    restored = world_points(ego, [1.0, 1.0], 0.7)
    assert np.allclose(restored, world)


def test_wrap_angle():
    assert abs(abs(wrap_angle(3.0 * math.pi)) - math.pi) < 1e-9
    assert abs(abs(wrap_angle(-3.0 * math.pi)) - math.pi) < 1e-9


def test_pose_track_interpolation():
    track = PoseTrack([0.0, 1.0], [0.0, 10.0], [0.0, 0.0], [0.0, 0.0])
    origin, heading = track.pose_at(0.25)
    assert np.allclose(origin, [2.5, 0.0])
    assert heading == pytest.approx(0.0)
    assert track.covers(0.0, 1.0)
    assert not track.covers(0.0, 1.5)


def test_pose_track_rejects_non_monotonic_time():
    with pytest.raises(ValueError):
        PoseTrack([0.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        PoseTrack([0.0], [0.0], [0.0], [0.0])


def test_pose_track_rejects_out_of_range_query():
    track = PoseTrack([0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 0.0])
    with pytest.raises(ValueError):
        track.pose_at(2.0)
