import json
import os

import numpy as np
import pytest

from uniscp.annotate.adapters import (
    adapt_root,
    adapt_sequence,
    canonical_caption_from_legacy,
    main,
    read_gps_imu,
    read_indexed_timestamps,
    read_pose_table,
)
from uniscp.build import build_benchmark
from uniscp.vocab import VOCAB

LEGACY = {
    "weather": {"condition": "cloudy", "illumination": "daytime"},
    "traffic_light": {"present": "no", "state": "unknown"},
    "traffic_sign": {"present": "no", "category": "none"},
    "participants": {"count": "1", "objects": [{"category": "vehicle", "direction": "front"}]},
    "hazard_region": {"present": "no", "type": "none", "direction": "unknown"},
    "forward_drivability": {"status": "clear"},
    "lane_keeping": {"status": "reasonable", "deviation": "slight_right"},
    "driving_advice": {"action": "keep"},
    "explanation": {"reason": "Maintain steady speed."},
}
VOCABULARY = {key: list(values) for key, values in VOCAB.items()}


def _write_pcd(path, points):
    lines = [
        "# .PCD v0.7",
        "VERSION 0.7",
        "FIELDS x y z intensity",
        "SIZE 4 4 4 4",
        "TYPE F F F F",
        "COUNT 1 1 1 1",
        "WIDTH %d" % len(points),
        "HEIGHT 1",
        "POINTS %d" % len(points),
        "DATA ascii",
    ]
    for point in points:
        lines.append("%f %f %f 1.0" % tuple(point))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _points():
    grid_x = np.arange(0.0, 40.0, 1.0)
    grid_y = np.arange(-5.0, 5.0, 1.0)
    xx, yy = np.meshgrid(grid_x, grid_y, indexing="ij")
    ground = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    axes = [np.arange(-2.0, 2.0, 0.5), np.arange(-1.0, 1.0, 0.5), np.arange(0.0, 1.5, 0.5)]
    car = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3) + np.array([12.0, 0.0, 0.8])
    return np.vstack([ground, car])


def _write_sequence(base, frames=6, lidar_hz=10.0, image_hz=20.0, nav_hz=20.0, subset="city"):
    base.mkdir(parents=True, exist_ok=True)
    lidar_root = base / "2_LIDAR" / "2_LIDAR"
    image_root = base / "1_IMAGE" / "1_IMAGE"
    nav_root = base / "4_NAVIGATION" / "4_NAVIGATION"
    caption_root = base / "6_CAPTION"
    for directory in (lidar_root / "PCD", image_root / "LEFT", nav_root, caption_root):
        directory.mkdir(parents=True, exist_ok=True)
    points = _points()
    start = 1636791285.0
    with open(lidar_root / "timestamp_lidar.txt", "w", encoding="utf-8") as handle:
        for index in range(frames):
            seconds = start + index / lidar_hz
            handle.write("%06d %d %09d\n" % (index, int(seconds), int(round((seconds % 1) * 1e9))))
            _write_pcd(lidar_root / "PCD" / ("%06d.pcd" % index), points)
    image_frames = int(frames * image_hz / lidar_hz)
    with open(image_root / "timestamp_image_left.txt", "w", encoding="utf-8") as handle:
        for index in range(image_frames):
            seconds = start + index / image_hz
            handle.write("%06d %d %09d\n" % (index, int(seconds), int(round((seconds % 1) * 1e9))))
            (image_root / "LEFT" / ("%06d.png" % index)).write_bytes(b"png")
    with open(nav_root / "GPS_IMU.txt", "w", encoding="utf-8") as handle:
        handle.write("# INDEX SECS NSECS yaw pitch roll lat lon alt Ve Vn Vu speed gpstime\n")
        for index in range(int(frames * nav_hz / lidar_hz) + 2):
            seconds = start + index / nav_hz
            handle.write(
                "%06d %d %09d 90.0 0.0 0.0 %.8f %.8f 10.0 0.0 0.0 0.0 0.0 0.0\n"
                % (index, int(seconds), int(round((seconds % 1) * 1e9)),
                   31.24393 + index * 1e-6, 121.04087 + index * 1e-6)
            )
    for index in range(image_frames):
        (caption_root / ("%06d.json" % index)).write_text(json.dumps(LEGACY), encoding="utf-8")
    return base


def test_canonical_caption_from_legacy_maps_old_schema():
    canonical = canonical_caption_from_legacy(LEGACY, VOCABULARY)
    assert canonical["weather"] == {"condition": "cloudy", "illumination": "day"}
    assert canonical["traffic_light"]["state"] == "absent"
    assert canonical["traffic_sign"]["category"] == "none"
    assert canonical["key_participants"]["primary"] == "car"
    assert canonical["forward_drivability"]["status"] == "free"
    assert canonical["lane_keeping"]["status"] == "right_deviation"
    assert canonical["driving_advice"]["action"] == "go straight"
    assert canonical["explanation"] == "Maintain steady speed."


def test_canonical_caption_keeps_present_sign_and_light():
    payload = json.loads(json.dumps(LEGACY))
    payload["traffic_light"] = {"present": "yes", "state": "red"}
    payload["traffic_sign"] = {"present": "yes", "category": "stop sign"}
    payload["hazard_region"] = {"present": "yes", "type": "roadwork"}
    canonical = canonical_caption_from_legacy(payload, VOCABULARY)
    assert canonical["traffic_light"]["state"] == "red"
    assert canonical["traffic_sign"]["category"] == "stop"
    assert canonical["hazard_region"]["type"] == "construction"


def test_read_gps_imu_heading_and_positions(tmp_path):
    path = tmp_path / "GPS_IMU.txt"
    path.write_text(
        "# header\n"
        "000000 100.0 0 90.0 0 0 31.24393 121.04087 10 0 0 0 0 0\n"
        "000001 101.0 0 90.0 0 0 31.24394 121.04088 10 0 0 0 0 0\n",
        encoding="utf-8",
    )
    table = read_gps_imu(str(path))
    assert table["t"].tolist() == [100.0, 101.0]
    assert table["x"][1] > table["x"][0]
    assert table["y"][1] > table["y"][0]
    assert abs(table["heading"][0]) < 1e-9


def test_read_indexed_timestamps(tmp_path):
    path = tmp_path / "ts.txt"
    path.write_text("000000 100 500000000\n000001 101 0\n", encoding="utf-8")
    table = read_indexed_timestamps(str(path))
    assert table[0] == pytest.approx(100.5)
    assert table[1] == pytest.approx(101.0)


def test_read_pose_table_odometry_quaternion(tmp_path):
    sequence = tmp_path / "CP"
    nav = sequence / "4_NAVIGATION" / "4_NAVIGATION"
    nav.mkdir(parents=True)
    lines = []
    for index in range(3):
        x, y = 10.0 * index, 0.0
        lines.append("%06d %d %09d %.6f %.6f %.6f 1.0 0.0 0.0 0.0" % (index, 100 + index, 0, x, y, 0.0))
    (nav / "GT_ODOM.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (nav / "GPS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    table = read_pose_table(str(sequence))
    assert table["source"] == "GT_ODOM.txt"
    assert table["x"][-1] == pytest.approx(20.0)
    assert abs(table["heading"][0]) < 1e-9


def test_read_pose_table_latlon_course(tmp_path):
    sequence = tmp_path / "RURAL"
    nav = sequence / "4_NAVIGATION" / "4_NAVIGATION"
    nav.mkdir(parents=True)
    lines = []
    for index in range(4):
        lines.append("%06d %d %09d %.8f %.8f 10.0" % (index, 200 + index, 0,
                                                      37.67000 + index * 1e-5, 128.70455))
    (nav / "GPS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    table = read_pose_table(str(sequence))
    assert table["source"] == "GPS.txt"
    assert table["y"][-1] > table["y"][0]
    assert abs(table["heading"][0] - np.pi / 2) < 0.2


def test_adapt_sequence_aligns_modalities(tmp_path):
    base = _write_sequence(tmp_path / "KUNSHAN", frames=6)
    sequence = adapt_sequence(str(base), "city", "KUNSHAN", vocab=VOCABULARY)
    assert sequence["subset"] == "city"
    assert sequence["sequence"] == "KUNSHAN"
    assert len(sequence["frames"]) == 6
    frame = sequence["frames"][0]
    assert os.path.isabs(frame["files"]["lidar"])
    assert frame["files"]["lidar"].endswith("000000.pcd")
    assert frame["files"]["image"].endswith(".png")
    assert frame["annotations"]["caption"]["weather"]["illumination"] == "day"
    assert frame["annotations"]["caption"]["driving_advice"]["action"] == "go straight"
    positions = [(item["pose"]["x"], item["pose"]["y"]) for item in sequence["frames"]]
    assert positions[-1][0] > positions[0][0]
    timestamps = [item["timestamp"] for item in sequence["frames"]]
    assert timestamps == sorted(timestamps)


def test_adapt_sequence_stride_and_limit(tmp_path):
    base = _write_sequence(tmp_path / "KUNSHAN", frames=8)
    sequence = adapt_sequence(str(base), "city", "KUNSHAN", vocab=VOCABULARY, max_frames=2, stride=2)
    assert [frame["frame_idx"] for frame in sequence["frames"]] == [0, 2]


def test_adapt_root_manifest_and_build(tmp_path):
    for name in ("SEQ_A", "SEQ_B", "SEQ_C"):
        _write_sequence(tmp_path / "dataset" / name, frames=60)
    out = tmp_path / "source"
    manifest = adapt_root(str(tmp_path / "dataset"), "city", str(out), max_frames=60)
    assert manifest["num_frames"] == 180
    assert (out / "city" / "SEQ_A.json").exists()
    assert len(json.loads((out / "adapter_manifest.json").read_text())["sequences"]) == 3

    from uniscp.annotate.config import AnnotationConfig
    from uniscp.annotate.pipeline import annotate_root

    annotated = annotate_root(str(out), str(tmp_path / "annotated"), config=AnnotationConfig(),
                              teacher=None, vocab_path=None)
    assert annotated["num_frames"] == 165
    direct = build_benchmark(str(out), str(tmp_path / "release_direct"), version="direct",
                             k_anchors=2, review_size=2)
    assert direct["num_records"] == 180
    built = build_benchmark(str(tmp_path / "annotated"), str(tmp_path / "release"), version="1.0.0",
                            k_anchors=2, review_size=2)
    assert built["num_records"] == 165
    assert built["num_sequences"] == 3


def test_adapter_cli(tmp_path, capsys):
    _write_sequence(tmp_path / "dataset" / "SEQ_A", frames=6)
    out = tmp_path / "source"
    manifest = main(["--root", str(tmp_path / "dataset"), "--subset", "city", "--out", str(out)])
    assert manifest["num_frames"] == 6
    printed = capsys.readouterr().out
    assert "SEQ_A" in printed
