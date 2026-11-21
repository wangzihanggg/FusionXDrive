import numpy as np

from uniscp.geometry import PoseTrack
from uniscp.waypoints import (
    HORIZON,
    NUM_WAYPOINTS,
    OFFSETS,
    build_waypoints,
    densify,
    is_valid_waypoints,
    path_length,
    speed_profile,
)


def _straight_track(speed=10.0, duration=10.0, dt=0.1):
    stamps = np.arange(0.0, duration + 1e-9, dt)
    return PoseTrack(stamps, speed * stamps, np.zeros_like(stamps), np.zeros_like(stamps))


def test_offsets_match_paper_protocol():
    assert NUM_WAYPOINTS == 8
    assert HORIZON == 4.0
    assert np.allclose(OFFSETS, [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])


def test_straight_motion_waypoints():
    track = _straight_track(speed=10.0)
    waypoints = build_waypoints(track, 0.0)
    assert waypoints.shape == (8, 2)
    assert np.allclose(waypoints[:, 0], 5.0 * np.arange(1, 9))
    assert np.allclose(waypoints[:, 1], 0.0)


def test_returns_none_without_horizon_coverage():
    track = _straight_track(speed=10.0, duration=4.0)
    assert build_waypoints(track, 0.0) is not None
    assert build_waypoints(track, 0.5) is None


def test_waypoints_are_ego_relative():
    stamps = np.arange(0.0, 10.0, 0.1)
    track = PoseTrack(stamps, 4.0 * stamps, 3.0 * stamps, np.zeros_like(stamps))
    waypoints = build_waypoints(track, 1.0)
    assert np.allclose(waypoints[0], [2.0, 1.5], atol=1e-9)


def test_speed_profile_constant():
    track = _straight_track(speed=8.0)
    waypoints = build_waypoints(track, 0.0)
    assert np.allclose(speed_profile(waypoints), 8.0, atol=1e-9)
    assert path_length(waypoints) == 32.0


def test_densify_shape_and_endpoints():
    track = _straight_track(speed=5.0)
    waypoints = build_waypoints(track, 0.0)
    dense = densify(waypoints, step=0.1)
    assert dense.shape == (41, 2)
    assert np.allclose(dense[0], [0.0, 0.0])
    assert np.allclose(dense[-1], waypoints[-1])


def test_validity_checks():
    good = np.array([[step, 0.0] for step in range(1, 9)], dtype=float)
    assert is_valid_waypoints(good)
    assert not is_valid_waypoints(good[:7])
    assert not is_valid_waypoints(good * np.nan)
    assert not is_valid_waypoints(good * 1000.0)
