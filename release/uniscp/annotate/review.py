import argparse
import csv
import json
import os

from ..audit import correction_rate, per_field_agreement
from ..splits import stratified_review_sample

# Paper Table S1 audits eight closed-set fields: weather and illumination are scored
# jointly as one "weather / illumination" field, matching vocab.FIELD_ACCURACY_FIELDS.
# ``condition`` is the "<weather>/<illumination>" composite built in flatten().
FIELDS = [
    "condition",
    "traffic_light.state",
    "traffic_sign.category",
    "key_participants.primary",
    "hazard_region.type",
    "forward_drivability.status",
    "lane_keeping.status",
    "driving_advice.action",
]


def _value(record, field):
    """Read an audit field from a flattened record (``condition`` is top level)."""
    if field == "condition":
        return record.get("condition")
    return _get(record["caption"], field)


def _get(payload, path):
    node = payload
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def flatten(root):
    records = []
    for subset in sorted(os.listdir(root)):
        subset_dir = os.path.join(root, subset)
        if not os.path.isdir(subset_dir):
            continue
        for name in sorted(os.listdir(subset_dir)):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(subset_dir, name), "r", encoding="utf-8") as handle:
                sequence = json.load(handle)
            for frame in sequence["frames"]:
                caption = frame["caption"]
                records.append({
                    "sample_id": "%s/%s/%06d" % (sequence["subset"], sequence["sequence"], int(frame["frame_idx"])),
                    "subset": sequence["subset"],
                    "sequence": sequence["sequence"],
                    "frame_idx": int(frame["frame_idx"]),
                    "caption": caption,
                    "weather": caption["weather"]["condition"],
                    "illumination": caption["weather"]["illumination"],
                    "condition": "%s/%s" % (caption["weather"]["condition"], caption["weather"]["illumination"]),
                })
    return records


def select_review_set(root, out_path, n=1200, seed=0, oversample=None):
    records = flatten(root)
    indices = stratified_review_sample(records, n=n, oversample=oversample, seed=seed)
    with open(out_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id"] + FIELDS)
        for index in indices:
            record = records[index]
            writer.writerow([record["sample_id"]] + ["" if _value(record, field) is None
                                                     else _value(record, field) for field in FIELDS])
    return {"selected": len(indices), "total": len(records), "path": out_path}


def agreement_report(automatic_path, reviewed_path, out_path=None):
    with open(automatic_path, "r", encoding="utf-8") as handle:
        automatic = json.load(handle) if automatic_path.endswith(".json") else [json.loads(line) for line in handle if line.strip()]
    with open(reviewed_path, "r", encoding="utf-8") as handle:
        reviewed = json.load(handle) if reviewed_path.endswith(".json") else [json.loads(line) for line in handle if line.strip()]
    report = {
        "per_field": per_field_agreement(automatic, reviewed, FIELDS),
        "correction_rate": correction_rate(automatic, reviewed, FIELDS),
        "num_samples": len(automatic),
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
            handle.write("\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sample the annotation audit set and report inter-annotator agreement")
    parser.add_argument("--root", help="annotated raw root")
    parser.add_argument("--out", default="review_sample.csv")
    parser.add_argument("--n", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--agreement-auto")
    parser.add_argument("--agreement-reviewed")
    parser.add_argument("--report", default=None)
    args = parser.parse_args(argv)
    if args.root:
        print(json.dumps(select_review_set(args.root, args.out, n=args.n, seed=args.seed), indent=2))
    if args.agreement_auto and args.agreement_reviewed:
        print(json.dumps(agreement_report(args.agreement_auto, args.agreement_reviewed, args.report), indent=2))


if __name__ == "__main__":
    main()
