import glob
import json
import os

from .geometry import PoseTrack, ned_yaw_to_heading, quat_to_yaw
from .schema import SUBSETS


def _heading_from_pose(pose):
    if pose is None:
        raise ValueError("frame missing pose")
    if "heading" in pose:
        return float(pose["heading"])
    if "qw" in pose:
        return quat_to_yaw(pose["qw"], pose["qx"], pose["qy"], pose["qz"])
    if "yaw_ned" in pose:
        return ned_yaw_to_heading(float(pose["yaw_ned"]))
    raise ValueError("pose needs heading, quaternion or yaw_ned")


def load_raw_sequence(path):
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    for key in ("subset", "sequence", "frames"):
        if key not in raw:
            raise ValueError("%s: missing %s" % (path, key))
    if raw["subset"] not in SUBSETS:
        raise ValueError("%s: unknown subset %s" % (path, raw["subset"]))
    frames = sorted(raw["frames"], key=lambda frame: (float(frame["timestamp"]), int(frame["frame_idx"])))
    if len(frames) < 2:
        raise ValueError("%s: need at least two frames" % path)
    for frame in frames:
        pose = frame.get("pose") or {}
        if "x" not in pose or "y" not in pose:
            raise ValueError("%s: frame %s missing planar pose" % (path, frame.get("frame_idx")))
    timestamps = [float(frame["timestamp"]) for frame in frames]
    xs = [float(frame["pose"]["x"]) for frame in frames]
    ys = [float(frame["pose"]["y"]) for frame in frames]
    headings = [_heading_from_pose(frame["pose"]) for frame in frames]
    track = PoseTrack(timestamps, xs, ys, headings)
    return {
        "subset": raw["subset"],
        "sequence": raw["sequence"],
        "route": raw.get("route"),
        "session": raw.get("session"),
        "meta": raw.get("meta", {}),
        "frames": frames,
        "track": track,
    }


def load_raw_root(root):
    sequences = []
    for subset in SUBSETS:
        for path in sorted(glob.glob(os.path.join(root, subset, "*.json"))):
            sequences.append(load_raw_sequence(path))
    if not sequences:
        raise ValueError("no raw sequences found under %s" % root)
    return sequences
