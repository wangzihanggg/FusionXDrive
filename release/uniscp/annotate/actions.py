import argparse
import json

import numpy as np

from ..anchors import fit_anchors, nearest_anchor
from ..waypoints import OFFSETS


def kinematic_action(waypoints, dt=0.5, turn_lateral=2.0, stop_distance=2.0, slow_speed=2.0):
    points = np.asarray(waypoints, dtype=float)
    x_end, y_end = float(points[-1, 0]), float(points[-1, 1])
    steps = np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], points]), axis=0), axis=1)
    speed = float(np.mean(steps) / dt)
    if x_end <= stop_distance:
        return "stop"
    if y_end >= turn_lateral:
        return "turn left"
    if y_end <= -turn_lateral:
        return "turn right"
    if speed < slow_speed:
        return "slow down"
    return "go straight"


def explanation_template(action, hazard, drivability, primary):
    parts = ["%s" % action]
    if drivability in ("blocked", "constrained", "slow"):
        parts.append("because the corridor ahead is %s" % drivability)
    elif hazard and hazard != "none":
        parts.append("because of %s in the path" % hazard.replace("_", " "))
    elif primary and primary != "none":
        parts.append("with %s ahead and sufficient clearance" % primary.replace("_", " "))
    else:
        parts.append("with a clear corridor ahead")
    return " ".join(parts)


class ActionModel:
    def __init__(self, anchors, actions):
        self.anchors = np.asarray(anchors, dtype=float)
        self.actions = list(actions)
        if len(self.anchors) != len(self.actions):
            raise ValueError("anchors and actions must align")

    @classmethod
    def from_file(cls, path):
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(payload["anchors"], payload["actions"])

    def action(self, waypoints):
        return self.actions[nearest_anchor(waypoints, self.anchors)]

    def to_dict(self):
        return {"anchors": np.round(self.anchors, 6).tolist(), "actions": self.actions, "offsets": OFFSETS.tolist()}


def fit_action_model(records, k=8, seed=0):
    train = [record for record in records if record.get("split", "train") == "train"]
    if len(train) < k:
        raise ValueError("need at least k training records")
    fitted = fit_anchors(np.array([record["waypoints"] for record in train], dtype=float), k=k, seed=seed)
    return ActionModel(fitted["anchors"], fitted["actions"])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit the trajectory action vocabulary on the training split")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    records = []
    with open(args.train_jsonl, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    model = fit_action_model(records, k=args.k, seed=args.seed)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(model.to_dict(), handle, indent=2, sort_keys=True)
        handle.write("\n")
    print("wrote %s (%d anchors)" % (args.out, len(model.actions)))
    return model


if __name__ == "__main__":
    main()
