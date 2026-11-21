import json
import os

import numpy as np

_PCD_TYPES = {"F": "f4", "I": "i4", "U": "u4"}
_PCD_SIZES = {("F", 4): "f4", ("F", 8): "f8", ("I", 4): "i4", ("I", 2): "i2", ("U", 1): "u1", ("U", 2): "u2", ("U", 4): "u4"}


def _load_pcd(path):
    with open(path, "rb") as handle:
        header = {}
        while True:
            line = handle.readline()
            if not line:
                raise ValueError("%s: truncated PCD header" % path)
            text = line.decode("ascii", errors="replace").strip()
            if not text or text.startswith("#"):
                continue
            key, _, value = text.partition(" ")
            header[key.upper()] = value.strip()
            if key.upper() == "DATA":
                break
        data_type = header["DATA"].lower()
        fields = header["FIELDS"].split()
        sizes = [int(item) for item in header["SIZE"].split()]
        types = header["TYPE"].split()
        counts = [int(item) for item in header.get("COUNT", " ".join(["1"] * len(fields))).split()]
        points = int(header.get("POINTS", "0"))
        if data_type == "ascii":
            table = np.loadtxt(handle, dtype=np.float64, ndmin=2)
            if table.size == 0:
                return np.zeros((0, 3), dtype=np.float32)
            indices = []
            cursor = 0
            for index, count in enumerate(counts):
                indices.append(cursor)
                cursor += count
            del sizes, types
            xyz = [table[:, indices[fields.index(name)]] for name in ("x", "y", "z")]
            return np.stack(xyz, axis=1).astype(np.float32)
        if data_type != "binary":
            raise NotImplementedError("%s: DATA %s is not supported" % (path, data_type))
        dt = []
        for field, size, kind, count in zip(fields, sizes, types, counts):
            base = _PCD_SIZES[(kind.upper(), size)]
            dt.append((field, base, (count,)) if count > 1 else (field, base))
        raw = np.frombuffer(handle.read(), dtype=np.dtype(dt), count=points)
        return np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float32)


def load_points(path):
    extension = os.path.splitext(path)[1].lower()
    if extension == ".npy":
        points = np.load(path)
    elif extension in (".bin", ".dat"):
        points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3]
    elif extension in (".txt", ".csv"):
        points = np.loadtxt(path, delimiter="," if extension == ".csv" else None, ndmin=2)[:, :3]
    elif extension == ".pcd":
        points = _load_pcd(path)
    else:
        raise ValueError("unsupported point cloud format: %s" % path)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    return points[np.all(np.isfinite(points), axis=1)]


def load_calib(path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    for key in ("K", "T_cam_ego"):
        if key not in payload:
            raise ValueError("%s: calib missing %s" % (path, key))
    K = np.asarray(payload["K"], dtype=float)
    T = np.asarray(payload["T_cam_ego"], dtype=float)
    if K.shape != (3, 3):
        raise ValueError("%s: K must be 3x3" % path)
    if T.shape != (4, 4):
        raise ValueError("%s: T_cam_ego must be 4x4" % path)
    return {
        "K": K,
        "T_cam_ego": T,
        "width": payload.get("width"),
        "height": payload.get("height"),
    }


def load_sequence_source(root):
    if not os.path.isdir(root):
        raise ValueError("source root does not exist: %s" % root)
    sequences = []
    for subset in sorted(os.listdir(root)):
        subset_dir = os.path.join(root, subset)
        if not os.path.isdir(subset_dir):
            continue
        for name in sorted(os.listdir(subset_dir)):
            if not name.endswith(".json") or name.startswith("."):
                continue
            path = os.path.join(subset_dir, name)
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            for key in ("subset", "sequence", "frames"):
                if key not in payload:
                    raise ValueError("%s: missing %s" % (path, key))
            payload["_path"] = path
            payload["_dir"] = subset_dir
            sequences.append(payload)
    if not sequences:
        raise ValueError("no sequence sources under %s" % root)
    return sequences


def resolve(base_dir, path):
    if path is None:
        return None
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(base_dir, path))
