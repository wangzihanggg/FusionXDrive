import argparse
import glob
import hashlib
import json
import os

import numpy as np

from ..geometry import quat_to_yaw, wrap_angle
from ..vocab import VOCAB, load_vocab, nearest_entry

ILLUMINATION = {"daytime": "day", "day": "day", "daylight": "day", "night": "night",
                "nighttime": "night", "dusk": "dusk", "dawn": "dawn"}
LIGHT_STATE = {"red": "red", "green": "green", "yellow": "yellow", "amber": "yellow",
               "flashing": "flashing", "unknown": "absent"}
PARTICIPANT = {"vehicle": "car", "car": "car", "sedan": "car", "suv": "car", "van": "car",
               "truck": "truck_bus", "bus": "truck_bus", "lorry": "truck_bus",
               "pedestrian": "pedestrian", "person": "pedestrian", "people": "pedestrian",
               "cyclist": "cyclist", "bicycle": "cyclist", "bike": "cyclist",
               "motorcycle": "motorcyclist", "motorbike": "motorcyclist", "scooter": "motorcyclist"}
DRIVABILITY = {"clear": "free", "reasonable": "free", "free": "free", "smooth": "free",
               "moderate": "slow", "congested": "slow", "slow": "slow",
               "narrow": "constrained", "constrained": "constrained",
               "blocked": "blocked", "obstructed": "blocked"}
LANE = {"none": "centered", "": "centered", "centered": "centered", "center": "centered",
        "reasonable": "centered", "slight_left": "left_deviation", "left": "left_deviation",
        "left_deviation": "left_deviation", "slight_right": "right_deviation",
        "right": "right_deviation", "right_deviation": "right_deviation",
        "not_applicable": "not_applicable"}
ACTION = {"keep": "go straight", "go": "go straight", "straight": "go straight",
          "accelerate": "go straight", "overtake": "go straight", "proceed": "go straight",
          "decelerate": "slow down", "brake": "slow down", "slow": "slow down",
          "stop": "stop", "halt": "stop", "turn_left": "turn left", "left": "turn left",
          "turn_right": "turn right", "right": "turn right"}


def _absent(payload, key="present"):
    if not isinstance(payload, dict):
        return False
    value = payload.get(key)
    if value is None:
        return False
    return str(value).strip().lower() in ("no", "none", "false", "0")


def _map(value, table, vocabulary):
    key = str(value).strip().lower()
    if key in table:
        return table[key]
    return nearest_entry(value, vocabulary)


def _has_dynamic_participants(payload):
    participants = payload.get("participants") or {}
    if participants.get("objects"):
        return True
    try:
        return int(str(participants.get("count", "0")).strip()) > 0
    except ValueError:
        return False


def canonical_caption_from_legacy(payload, vocab=None):
    vocab = vocab or VOCAB
    weather = payload.get("weather") or {}
    light = payload.get("traffic_light") or {}
    sign = payload.get("traffic_sign") or {}
    participants = payload.get("participants") or {}
    hazard = payload.get("hazard_region") or {}
    drivability = payload.get("forward_drivability") or {}
    lane = payload.get("lane_keeping") or {}
    advice = payload.get("driving_advice") or {}
    explanation = payload.get("explanation")
    sign_value = sign.get("category") if isinstance(sign, dict) else None
    hazard_value = hazard.get("type") if isinstance(hazard, dict) else None

    objects = participants.get("objects") or []
    primary = "none"
    for item in objects:
        category = item.get("category") if isinstance(item, dict) else item
        primary = _map(category, PARTICIPANT, vocab["participant"])
        if primary != "none":
            break

    if isinstance(explanation, dict):
        explanation = explanation.get("reason") or explanation.get("text") or explanation.get("explanation") or ""
    deviation = lane.get("deviation")
    lane_status = LANE.get(str(deviation).strip().lower()) if deviation else None
    if lane_status is None:
        lane_status = _map(lane.get("status", "centered"), LANE, vocab["lane_keeping"])

    return {
        "weather": {
            "condition": _map(weather.get("condition", "sunny"), {}, vocab["weather"]),
            "illumination": _map(weather.get("illumination", "day"), ILLUMINATION, vocab["illumination"]),
        },
        "traffic_light": {
            "state": "absent" if _absent(light) else _map(light.get("state", "unknown"), LIGHT_STATE, vocab["traffic_light"]),
        },
        "traffic_sign": {
            "category": "none" if (_absent(sign) or sign_value in (None, "")) else _map(sign_value, {}, vocab["traffic_sign"]),
        },
        "key_participants": {"primary": primary},
        "hazard_region": {
            "type": "none" if (_absent(hazard) or hazard_value in (None, "")) else _map(hazard_value, {}, vocab["hazard"]),
        },
        "forward_drivability": {
            "status": _map(drivability.get("status", "free"), DRIVABILITY, vocab["drivability"]),
        },
        "lane_keeping": {"status": lane_status},
        "driving_advice": {
            "action": _map(advice.get("action", "keep"), ACTION, vocab["suggestion"]),
        },
        "explanation": str(explanation or "").strip() or "proceed along the current lane",
    }


def read_gps_imu(path):
    rows = np.loadtxt(path, comments="#", ndmin=2)
    if rows.shape[0] < 2:
        raise ValueError("%s: need at least two poses" % path)
    order = np.argsort(rows[:, 1] + rows[:, 2] * 1e-9)
    rows = rows[order]
    timestamps = rows[:, 1] + rows[:, 2] * 1e-9
    yaw = rows[:, 3]
    lat = rows[:, 6]
    lon = rows[:, 7]
    latitude0, longitude0 = lat[0], lon[0]
    mean_latitude = np.radians((lat + latitude0) / 2.0)
    x = np.radians(lon - longitude0) * 6371000.0 * np.cos(mean_latitude)
    y = np.radians(lat - latitude0) * 6371000.0
    heading = np.array([wrap_angle(0.5 * np.pi - np.radians(value)) for value in yaw])
    return {"t": timestamps, "x": x, "y": y, "heading": heading}


def _enu(lat, lon):
    latitude0, longitude0 = lat[0], lon[0]
    mean_latitude = np.radians((lat + latitude0) / 2.0)
    x = np.radians(lon - longitude0) * 6371000.0 * np.cos(mean_latitude)
    y = np.radians(lat - latitude0) * 6371000.0
    return x, y


def _course_heading(x, y):
    dx, dy = np.diff(x), np.diff(y)
    heading = np.arctan2(dy, dx)
    heading = np.concatenate([[heading[0] if len(heading) else 0.0], heading])
    for index in range(1, len(heading)):
        if not np.isfinite(heading[index]) or (abs(dx[index - 1]) + abs(dy[index - 1]) < 1e-6):
            heading[index] = heading[index - 1]
    return np.array([wrap_angle(value) for value in heading])


def read_pose_table(sequence_dir):
    nav_dir = _subdir(sequence_dir, "4_NAVIGATION")
    if nav_dir is None:
        raise ValueError("%s: missing 4_NAVIGATION" % sequence_dir)
    rows = None
    for name in ("GT_ODOM.txt", "GPS_IMU.txt", "GPS.txt"):
        path = os.path.join(nav_dir, name)
        if not os.path.exists(path):
            continue
        candidate = np.loadtxt(path, comments="#", ndmin=2)
        if candidate.shape[1] >= 6:
            rows = candidate
            source = name
            break
    if rows is None or rows.shape[0] < 2:
        raise ValueError("%s: no usable pose table" % sequence_dir)
    timestamps = rows[:, 1] + rows[:, 2] * 1e-9
    order = np.argsort(timestamps)
    rows, timestamps = rows[order], timestamps[order]
    columns = rows.shape[1]
    if columns >= 14:
        yaw, lat, lon = rows[:, 3], rows[:, 6], rows[:, 7]
        x, y = _enu(lat, lon)
        heading = np.array([wrap_angle(0.5 * np.pi - np.radians(value)) for value in yaw])
    elif columns == 10:
        x, y = rows[:, 3], rows[:, 4]
        heading = np.array([wrap_angle(quat_to_yaw(row[6], row[7], row[8], row[9])) for row in rows])
    else:
        lat, lon = rows[:, 3], rows[:, 4]
        x, y = _enu(lat, lon)
        heading = _course_heading(x, y)
    return {"t": timestamps, "x": x, "y": y, "heading": heading, "source": source}


def read_indexed_timestamps(path):
    table = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 3:
                continue
            table[int(parts[0])] = float(parts[1]) + float(parts[2]) * 1e-9
    if not table:
        raise ValueError("%s: no timestamps" % path)
    return table


def _subdir(base, name):
    direct = os.path.join(base, name)
    nested = os.path.join(direct, name)
    if os.path.isdir(nested):
        return nested
    return direct if os.path.isdir(direct) else None


def _pose_at(table, timestamp):
    index = int(np.searchsorted(table["t"], timestamp))
    index = min(max(index, 0), len(table["t"]) - 1)
    if 0 < index < len(table["t"]):
        before, after = index - 1, index
        span = table["t"][after] - table["t"][before]
        ratio = 0.0 if span <= 0 else (timestamp - table["t"][before]) / span
        x = table["x"][before] + ratio * (table["x"][after] - table["x"][before])
        y = table["y"][before] + ratio * (table["y"][after] - table["y"][before])
        heading = table["heading"][before] + ratio * (table["heading"][after] - table["heading"][before])
    else:
        x, y, heading = table["x"][index], table["y"][index], table["heading"][index]
    return float(x), float(y), float(wrap_angle(heading))


def adapt_sequence(sequence_dir, subset, sequence, vocab=None, max_frames=None, stride=1,
                   master="lidar"):
    vocab = vocab or VOCAB
    lidar_dir = _subdir(sequence_dir, "2_LIDAR")
    image_dir = _subdir(sequence_dir, "1_IMAGE")
    caption_dir = _subdir(sequence_dir, "6_CAPTION")
    nav_dir = _subdir(sequence_dir, "4_NAVIGATION")
    if lidar_dir is None or nav_dir is None:
        raise ValueError("%s: missing 2_LIDAR or 4_NAVIGATION" % sequence_dir)
    lidar_ts = read_indexed_timestamps(os.path.join(lidar_dir, "timestamp_lidar.txt"))
    image_ts = read_indexed_timestamps(os.path.join(image_dir, "timestamp_image_left.txt")) if image_dir else {}
    poses = read_pose_table(sequence_dir)
    captions = {}
    if caption_dir:
        for path in sorted(glob.glob(os.path.join(caption_dir, "*.json"))):
            captions[int(os.path.splitext(os.path.basename(path))[0])] = path
    image_items = sorted(image_ts.items())
    lidar_items = sorted(lidar_ts.items())
    radar_items = sorted(read_indexed_timestamps(os.path.join(_subdir(sequence_dir, "3_RADAR"),
                                                              "timestamp_radar.txt")).items()) \
        if _subdir(sequence_dir, "3_RADAR") else []
    frames = []
    skipped_captions = 0
    repaired_captions = 0
    def _nearest_index(items, stamp):
        if len(items) == 0:
            return None
        times = items[:, 0]
        position = int(np.searchsorted(times, stamp))
        candidates = [index for index in (position - 1, position) if 0 <= index < len(times)]
        best = min(candidates, key=lambda index: abs(times[index] - stamp))
        return int(items[best, 1])

    def _as_array(items):
        return np.asarray([[time, index] for index, time in items], dtype=float) if items else np.zeros((0, 2))

    lidar_table = _as_array(lidar_items)
    radar_table = _as_array(radar_items)
    image_table = _as_array(image_items)
    schedule = image_items if master == "image" else sorted(lidar_ts.items())
    for order, (index, timestamp) in enumerate(schedule):
        if order % stride:
            continue
        if max_frames is not None and len(frames) >= max_frames:
            break
        if master == "image":
            image_index = index
        else:
            image_index = _nearest_index(image_table, timestamp)
        image_path = None
        if image_index is not None and image_dir:
            candidate = os.path.join(image_dir, "LEFT", "%06d.png" % image_index)
            image_path = candidate if os.path.exists(candidate) else None
        lidar_index = _nearest_index(lidar_table, timestamp)
        if lidar_index is None:
            lidar_index = index
        radar_index = _nearest_index(radar_table, timestamp)
        caption_index = image_index if image_index in captions else index
        caption_path = captions.get(caption_index)
        if caption_path is None:
            continue
        legacy = None
        try:
            with open(caption_path, "r", encoding="utf-8") as handle:
                legacy = json.load(handle)
        except (OSError, ValueError):
            for back in range(1, 6):
                alternative = captions.get(caption_index - back)
                if alternative is None:
                    continue
                try:
                    with open(alternative, "r", encoding="utf-8") as handle:
                        legacy = json.load(handle)
                    repaired_captions += 1
                    break
                except (OSError, ValueError):
                    continue
            if legacy is None:
                skipped_captions += 1
                continue
        x, y, heading = _pose_at(poses, timestamp)
        frames.append({
            "frame_idx": int(index),
            "timestamp": round(float(timestamp), 6),
            "pose": {"x": round(x, 4), "y": round(y, 4), "heading": round(heading, 6)},
            "files": {
                "lidar": os.path.abspath(os.path.join(lidar_dir, "PCD", "%06d.pcd" % lidar_index)),
                "image": os.path.abspath(image_path) if image_path else None,
                "radar": os.path.abspath(os.path.join(_subdir(sequence_dir, "3_RADAR"), "PCD",
                                                      "%06d.pcd" % radar_index))
                if radar_index is not None else None,
            },
            "annotations": {"caption": canonical_caption_from_legacy(legacy, vocab)},
            "flags": {"dynamic_participants": _has_dynamic_participants(legacy)},
        })
    if len(frames) < 2:
        raise ValueError("%s: fewer than two aligned frames" % sequence_dir)
    return {
        "subset": subset,
        "sequence": sequence,
        "route": sequence,
        "session": sequence,
        "frames": frames,
        "meta": {"skipped_captions": skipped_captions, "repaired_captions": repaired_captions},
    }


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adapt_root(root, subset, out_root, vocab_path=None, max_frames=None, stride=1, pattern="*",
               master="lidar"):
    vocab = load_vocab(vocab_path)
    candidates = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and _subdir(path, "2_LIDAR") is not None and glob.glob(os.path.join(path, pattern)):
            candidates.append((name, path))
    if not candidates:
        direct = root if _subdir(root, "2_LIDAR") is not None else None
        if direct is None:
            raise ValueError("%s: no sequence directories with 2_LIDAR" % root)
        candidates = [(os.path.basename(os.path.normpath(root)), root)]
    os.makedirs(os.path.join(out_root, subset), exist_ok=True)
    written = []
    for name, path in candidates:
        sequence = adapt_sequence(path, subset, name, vocab=vocab, max_frames=max_frames,
                                   stride=stride, master=master)
        target = os.path.join(out_root, subset, "%s.json" % name)
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(sequence, handle, indent=2, sort_keys=True)
            handle.write("\n")
        written.append({"sequence": name, "frames": len(sequence["frames"]),
                        "sha256": _sha256(target), "file": os.path.relpath(target, out_root)})
    manifest = {
        "source_root": os.path.abspath(root),
        "subset": subset,
        "sequences": written,
        "num_frames": sum(item["frames"] for item in written),
    }
    with open(os.path.join(out_root, "adapter_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert a UniSCP-style source tree into annotation inputs")
    parser.add_argument("--root", required=True, help="sequence directory or dataset root")
    parser.add_argument("--subset", required=True, choices=["city", "rural", "campus"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--vocab", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args(argv)
    manifest = adapt_root(args.root, args.subset, args.out, vocab_path=args.vocab,
                          max_frames=args.max_frames, stride=args.stride)
    print(json.dumps({"num_frames": manifest["num_frames"],
                      "sequences": [item["sequence"] for item in manifest["sequences"]]},
                     indent=2, sort_keys=True))
    return manifest


if __name__ == "__main__":
    main()
