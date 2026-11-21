import math

import numpy as np


def quat_to_yaw(qw, qx, qy, qz):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def ned_yaw_to_heading(yaw_ned):
    return 0.5 * math.pi - yaw_ned


def wrap_angle(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def ego_points(world_xy, origin_xy, heading):
    delta = np.asarray(world_xy, dtype=float) - np.asarray(origin_xy, dtype=float)
    c, s = math.cos(heading), math.sin(heading)
    x = c * delta[..., 0] + s * delta[..., 1]
    y = -s * delta[..., 0] + c * delta[..., 1]
    return np.stack([x, y], axis=-1)


def world_points(ego_xy, origin_xy, heading):
    ego = np.asarray(ego_xy, dtype=float)
    c, s = math.cos(heading), math.sin(heading)
    x = c * ego[..., 0] - s * ego[..., 1] + origin_xy[0]
    y = s * ego[..., 0] + c * ego[..., 1] + origin_xy[1]
    return np.stack([x, y], axis=-1)


class PoseTrack:
    def __init__(self, timestamps, xs, ys, headings):
        self.t = np.asarray(timestamps, dtype=float)
        self.x = np.asarray(xs, dtype=float)
        self.y = np.asarray(ys, dtype=float)
        self.heading = np.asarray(headings, dtype=float)
        if not (self.t.shape == self.x.shape == self.y.shape == self.heading.shape):
            raise ValueError("pose arrays must share shape")
        if self.t.size < 2:
            raise ValueError("pose track needs at least two poses")
        if np.any(np.diff(self.t) <= 0.0):
            raise ValueError("pose timestamps must be strictly increasing")
        self._unwrapped = np.unwrap(self.heading)

    @property
    def duration(self):
        return float(self.t[-1] - self.t[0])

    def covers(self, t0, horizon, tol=1e-6):
        return (self.t[0] - tol) <= t0 and (t0 + horizon) <= (self.t[-1] + tol)

    def pose_at(self, t):
        if t < self.t[0] - 1e-6 or t > self.t[-1] + 1e-6:
            raise ValueError("time %.6f outside pose track [%.6f, %.6f]" % (t, self.t[0], self.t[-1]))
        x = float(np.interp(t, self.t, self.x))
        y = float(np.interp(t, self.t, self.y))
        heading = float(np.interp(t, self.t, self._unwrapped))
        return np.array([x, y]), wrap_angle(heading)
