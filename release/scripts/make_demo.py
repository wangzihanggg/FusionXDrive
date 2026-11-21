import argparse
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def make_frames(count, speed, turn_rate, dt, caption):
    frames = []
    x = y = heading = 0.0
    for index in range(count):
        frames.append({
            "frame_idx": index,
            "timestamp": round(index * dt, 6),
            "pose": {"x": round(x, 6), "y": round(y, 6), "heading": round(heading, 6)},
            "sensors": {
                "camera": "camera/%06d.jpg" % index,
                "lidar": "lidar/%06d.bin",
                "radar": "radar/%06d.bin",
            },
            "caption": caption,
            "flags": {"dynamic_participants": bool(index % 3)},
        })
        x += speed * math.cos(heading) * dt
        y += speed * math.sin(heading) * dt
        heading += turn_rate * dt
    return frames


def caption_for(weather, illumination, action):
    return {
        "weather": {"condition": weather, "illumination": illumination},
        "traffic_light": {"state": "green"},
        "traffic_sign": {"category": "speed_limit"},
        "key_participants": {"primary": "car"},
        "hazard_region": {"type": "none" if action != "construction" else "construction"},
        "forward_drivability": {"status": "free"},
        "lane_keeping": {"status": "centered"},
        "driving_advice": {"action": "go straight" if action != "construction" else "slow down"},
        "explanation": "the lane is clear and the ego vehicle proceeds smoothly",
    }


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic UniSCP raw root and predictions")
    parser.add_argument("--out", default="demo")
    parser.add_argument("--sequences", type=int, default=3)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    raw = os.path.join(args.out, "raw")
    weathers = [("sunny", "day"), ("cloudy", "day"), ("foggy", "night"), ("rainy", "dusk")]
    for subset in ("city", "rural", "campus"):
        os.makedirs(os.path.join(raw, subset), exist_ok=True)
        for index in range(args.sequences):
            weather, illumination = weathers[(index + args.sequences) % len(weathers)]
            speed = rng.choice([3.0, 6.0, 9.0, 12.0])
            turn = rng.choice([0.0, 0.0, 0.05, -0.05])
            payload = {
                "subset": subset,
                "sequence": "%s_seq_%02d" % (subset, index),
                "route": "%s_route_%d" % (subset, index),
                "session": "%s_session_%d" % (subset, index),
                "frames": make_frames(args.frames, speed, turn, 0.5,
                                      caption_for(weather, illumination, "construction" if index == 0 else "clear")),
            }
            path = os.path.join(raw, subset, "seq_%02d.json" % index)
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)

    from uniscp.build import build_benchmark, load_benchmark

    release = os.path.join(args.out, "release")
    manifest = build_benchmark(raw, release, version="demo", seed=args.seed, k_anchors=8, review_size=40)
    print("benchmark: %d records, %d sequences" % (manifest["num_records"], manifest["num_sequences"]))

    records = load_benchmark(os.path.join(release, "uniscp-demo.jsonl"))
    predictions = []
    for record in records:
        caption = json.loads(json.dumps(record["caption"]))
        if rng.random() < 0.15:
            caption["driving_advice"]["action"] = rng.choice(["stop", "slow down", "turn left"])
        if rng.random() < 0.10:
            caption["weather"]["illumination"] = rng.choice(["day", "night", "dusk"])
        waypoints = [[x + rng.gauss(0.0, 0.4), y + rng.gauss(0.0, 0.2)] for x, y in record["waypoints"]]
        predictions.append({"sample_id": record["sample_id"], "caption": caption, "waypoints": waypoints})

    pred_path = os.path.join(args.out, "predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")

    from uniscp.eval.cli import main as evaluate_main

    evaluate_main([
        "--gt", os.path.join(release, "uniscp-demo.jsonl"),
        "--pred", pred_path,
        "--out", os.path.join(args.out, "report.json"),
    ])


if __name__ == "__main__":
    main()
