import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uniscp.annotate.config import AnnotationConfig
from uniscp.annotate.pipeline import annotate_root
from uniscp.annotate.teacher import StubTeacher
from uniscp.build import build_benchmark, load_benchmark
from uniscp.eval.cli import main as evaluate_main

CALIB = {
    "K": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
    "T_cam_ego": [[0.0, -1.0, 0.0, 0.0],
                  [0.0, 0.0, -1.0, 0.0],
                  [1.0, 0.0, 0.0, 0.0],
                  [0.0, 0.0, 0.0, 1.0]],
    "width": 640,
    "height": 480,
}


def scene_points(car_offset):
    grid_x = np.arange(0.0, 40.0, 1.0)
    grid_y = np.arange(-5.0, 5.0, 1.0)
    xx, yy = np.meshgrid(grid_x, grid_y, indexing="ij")
    ground = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=1)
    axes = [np.arange(-2.0, 2.0, 0.4), np.arange(-1.0, 1.0, 0.4), np.arange(0.0, 1.6, 0.4)]
    car = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    car = car + np.array([12.0, float(car_offset), 0.8])
    return np.vstack([ground, car]).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Synthetic end-to-end demo: annotate -> build -> evaluate")
    parser.add_argument("--out", default="examples/annotation_demo")
    parser.add_argument("--sequences", type=int, default=2)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    source = os.path.join(args.out, "source")
    for subset_index, subset in enumerate(("city", "rural", "campus")):
        subset_dir = os.path.join(source, subset)
        data_dir = os.path.join(subset_dir, "data")
        os.makedirs(data_dir, exist_ok=True)
        with open(os.path.join(data_dir, "calib.json"), "w", encoding="utf-8") as handle:
            json.dump(CALIB, handle)
        np.save(os.path.join(data_dir, "points.npy"), scene_points(car_offset=0.0))
        with open(os.path.join(data_dir, "frame.jpg"), "wb") as handle:
            handle.write(b"synthetic")
        for sequence_index in range(args.sequences):
            frames = []
            turn = 0.02 * (sequence_index - 1)
            for index in range(args.frames):
                heading = turn * index
                frames.append({
                    "frame_idx": index,
                    "timestamp": index * 0.5,
                    "pose": {"x": 8.0 * index * 0.5, "y": 0.0, "heading": heading},
                    "files": {"lidar": "data/points.npy", "calib": "data/calib.json", "image": "data/frame.jpg"},
                })
            payload = {
                "subset": subset,
                "sequence": "%s_seq_%02d" % (subset, sequence_index),
                "route": "%s_route_%d" % (subset, sequence_index),
                "session": "%s_session_%d" % (subset, sequence_index),
                "frames": frames,
            }
            path = os.path.join(subset_dir, "%s_seq_%02d.json" % (subset, sequence_index))
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)

    annotated = os.path.join(args.out, "annotated")
    manifest = annotate_root(source, annotated, config=AnnotationConfig(), teacher=StubTeacher())
    print("annotated %d frames over %d sequences" % (manifest["num_frames"], manifest["num_sequences"]))

    release = os.path.join(args.out, "release")
    built = build_benchmark(annotated, release, version="demo", seed=args.seed, k_anchors=8, review_size=20)
    print("benchmark: %d records over %d sequences" % (built["num_records"], built["num_sequences"]))

    records = load_benchmark(os.path.join(release, "uniscp-demo.jsonl"))
    predictions = []
    for record in records:
        caption = json.loads(json.dumps(record["caption"]))
        if rng.random() < 0.2:
            caption["driving_advice"]["action"] = rng.choice(["stop", "slow down", "turn left"])
        if rng.random() < 0.15:
            caption["forward_drivability"]["status"] = rng.choice(["free", "slow", "constrained"])
        points = [[x + rng.gauss(0.0, 0.3), y + rng.gauss(0.0, 0.15)] for x, y in record["waypoints"]]
        predictions.append({"sample_id": record["sample_id"], "caption": caption, "waypoints": points})
    prediction_path = os.path.join(args.out, "predictions.jsonl")
    with open(prediction_path, "w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")

    evaluate_main(["--gt", os.path.join(release, "uniscp-demo.jsonl"),
                   "--pred", prediction_path,
                   "--out", os.path.join(args.out, "report.json")])


if __name__ == "__main__":
    main()
