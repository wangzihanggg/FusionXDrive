import json

import numpy as np
import pytest

from uniscp.annotate.sources import load_calib, load_points, load_sequence_source, resolve


def test_load_npy_points(tmp_path):
    path = tmp_path / "points.npy"
    np.save(path, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32))
    points = load_points(str(path))
    assert points.shape == (2, 3)
    assert points[1].tolist() == [4.0, 5.0, 6.0]


def test_load_bin_points(tmp_path):
    path = tmp_path / "points.bin"
    array = np.array([[1.0, 2.0, 3.0, 0.5], [4.0, 5.0, 6.0, 0.1]], dtype=np.float32)
    array.tofile(path)
    points = load_points(str(path))
    assert points.shape == (2, 3)
    assert np.allclose(points[0], [1.0, 2.0, 3.0])


def test_load_ascii_pcd(tmp_path):
    path = tmp_path / "points.pcd"
    path.write_text(
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\n"
        "COUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n"
        "1.0 2.0 3.0 0.5\n4.0 5.0 6.0 0.2\n",
        encoding="utf-8",
    )
    points = load_points(str(path))
    assert points.shape == (2, 3)
    assert np.allclose(points[1], [4.0, 5.0, 6.0])


def test_load_binary_pcd(tmp_path):
    path = tmp_path / "points.pcd"
    header = (
        "VERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        "WIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4")])
    body = np.array([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], dtype=dtype).tobytes()
    path.write_bytes(header + body)
    points = load_points(str(path))
    assert points.shape == (2, 3)
    assert np.allclose(points[0], [1.0, 2.0, 3.0])


def test_load_points_rejects_unknown_format(tmp_path):
    path = tmp_path / "points.xyz"
    path.write_text("1 2 3\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_points(str(path))


def test_load_calib(tmp_path):
    path = tmp_path / "calib.json"
    path.write_text(json.dumps({"K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                                "T_cam_ego": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                                "width": 640, "height": 480}), encoding="utf-8")
    calib = load_calib(str(path))
    assert calib["K"].shape == (3, 3)
    assert calib["T_cam_ego"].shape == (4, 4)
    assert calib["width"] == 640


def test_load_calib_validates_shapes(tmp_path):
    path = tmp_path / "calib.json"
    path.write_text(json.dumps({"K": [[1, 0], [0, 1]],
                                "T_cam_ego": np.eye(4).tolist()}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_calib(str(path))
    path.write_text(json.dumps({"T_cam_ego": np.eye(4).tolist()}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_calib(str(path))


def test_resolve_relative(tmp_path):
    assert resolve(str(tmp_path), "a/b.json") == str(tmp_path / "a" / "b.json")
    assert resolve(str(tmp_path), "/abs/c.json") == "/abs/c.json"
    assert resolve(str(tmp_path), None) is None


def test_load_sequence_source(tmp_path):
    (tmp_path / "city").mkdir()
    payload = {"subset": "city", "sequence": "seq_0", "frames": [{"timestamp": 0.0}]}
    (tmp_path / "city" / "seq_0.json").write_text(json.dumps(payload), encoding="utf-8")
    sequences = load_sequence_source(str(tmp_path))
    assert len(sequences) == 1
    assert sequences[0]["_dir"] == str(tmp_path / "city")
    with pytest.raises(ValueError):
        load_sequence_source(str(tmp_path / "missing"))
