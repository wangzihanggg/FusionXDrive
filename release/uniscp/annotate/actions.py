import argparse
import json

import numpy as np

from ..anchors import classify_anchor, fit_anchors, nearest_anchor
from ..waypoints import OFFSETS


def kinematic_action(waypoints):
    """Bootstrap action for a single trajectory, using the anchor classifier.

    There is exactly one geometric rule for the action vocabulary: the one in
    :func:`uniscp.anchors.classify_anchor`.  "slow down" is *not* decidable from a
    single trajectory -- :func:`uniscp.anchors.anchor_actions` assigns it to straight
    clusters whose progress is below ``SLOW_RATIO`` times the median straight progress
    of the fitted anchor set.  A bootstrap pass (no ``--actions``) therefore emits only
    ``go straight`` / ``turn left`` / ``turn right`` / ``stop``; run the pipeline again
    with an action model fitted on the training split to obtain the released labels.
    """
    points = np.asarray(waypoints, dtype=float).reshape(-1, 2)
    return classify_anchor(points)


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
