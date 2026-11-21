import numpy as np

from .geometry import ego_points

HORIZON = 4.0
NUM_WAYPOINTS = 8
OFFSETS = np.round(np.arange(1, NUM_WAYPOINTS + 1) * (HORIZON / NUM_WAYPOINTS), 6)


def build_waypoints(track, t0, offsets=OFFSETS):
    offsets = np.asarray(offsets, dtype=float)
    horizon = float(offsets[-1])
    if not track.covers(t0, horizon):
        return None
    origin, heading = track.pose_at(t0)
    future = np.array([track.pose_at(t0 + dt)[0] for dt in offsets])
    return ego_points(future, origin, heading)


def build_partial_waypoints(track, t0, offsets=OFFSETS):
    offsets = np.asarray(offsets, dtype=float)
    available = float(track.t[-1] - t0)
    keep = offsets[offsets <= available + 1e-6]
    if keep.size == 0:
        return None
    origin, heading = track.pose_at(t0)
    future = np.array([track.pose_at(t0 + dt)[0] for dt in keep])
    return ego_points(future, origin, heading)


def speed_profile(waypoints, offsets=OFFSETS):
    points = np.asarray(waypoints, dtype=float)
    offsets = np.asarray(offsets, dtype=float)
    stamps = np.concatenate([[0.0], offsets])
    track = np.vstack([np.zeros((1, 2)), points])
    deltas = np.diff(track, axis=0)
    dt = np.diff(stamps)
    return np.linalg.norm(deltas, axis=1) / dt


def path_length(waypoints):
    points = np.asarray(waypoints, dtype=float)
    return float(np.sum(np.linalg.norm(np.diff(np.vstack([np.zeros(2), points]), axis=0), axis=1)))


def densify(waypoints, offsets=OFFSETS, step=0.1):
    offsets = np.asarray(offsets, dtype=float)
    points = np.asarray(waypoints, dtype=float)
    stamps = np.concatenate([[0.0], offsets])
    track = np.vstack([np.zeros((1, 2)), points])
    grid = np.arange(0.0, offsets[-1] + 1e-9, step)
    xs = np.interp(grid, stamps, track[:, 0])
    ys = np.interp(grid, stamps, track[:, 1])
    return np.stack([xs, ys], axis=-1)


def is_valid_waypoints(waypoints, offsets=OFFSETS, max_finite=200.0):
    arr = np.asarray(waypoints, dtype=float)
    if arr.shape != (len(offsets), 2):
        return False
    if not np.all(np.isfinite(arr)):
        return False
    if np.max(np.abs(arr)) > max_finite:
        return False
    steps = np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], arr]), axis=0), axis=1)
    return bool(np.all(steps > 1e-4))
