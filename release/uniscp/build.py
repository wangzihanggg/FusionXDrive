import collections
import hashlib
import json
import os

import numpy as np

from .anchors import fit_anchors, nearest_anchor
from .ingest import load_raw_root
from .schema import validate_record
from .splits import assign_splits, check_leakage, stratified_review_sample
from .stats import benchmark_stats, caption_distributions, condition_joint_distribution, split_subset_matrix
from .vocab import load_vocab, nearest_entry
from .waypoints import OFFSETS, build_partial_waypoints, build_waypoints, is_valid_waypoints

CAPTION_MAP = [
    ("weather", "condition", "weather"),
    ("weather", "illumination", "illumination"),
    ("traffic_light", "state", "traffic_light"),
    ("traffic_sign", "category", "traffic_sign"),
    ("key_participants", "primary", "participant"),
    ("hazard_region", "type", "hazard"),
    ("forward_drivability", "status", "drivability"),
    ("lane_keeping", "status", "lane_keeping"),
    ("driving_advice", "action", "suggestion"),
]


def canonicalize_caption(raw_caption, vocab):
    caption = {}
    for top, sub, key in CAPTION_MAP:
        node = raw_caption.get(top, {})
        value = node.get(sub) if isinstance(node, dict) else None
        canonical = nearest_entry(value, vocab[key])
        caption.setdefault(top, {})[sub] = canonical
    explanation = raw_caption.get("explanation", "")
    caption["explanation"] = str(explanation).strip()
    return caption


def _union_find_components(sequences):
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    nodes = [(seq["subset"], seq["sequence"]) for seq in sequences]
    first_by_link = {}
    for node, seq in zip(nodes, sequences):
        find(node)
        for key in ("route", "session"):
            value = seq.get(key)
            if value is None:
                continue
            token = (key, seq["subset"], str(value))
            if token in first_by_link:
                union(node, first_by_link[token])
            else:
                first_by_link[token] = node
    components = collections.defaultdict(list)
    for node in nodes:
        components[find(node)].append(node)
    return {root: sorted(members) for root, members in components.items()}


def _component_name(component):
    subset = component[0][0]
    return "%s:%s" % (subset, component[0][1])


def build_records(sequences, vocab, min_horizon_success=1.0):
    records = []
    dropped = collections.Counter()
    for seq in sequences:
        track = seq["track"]
        route = seq.get("route")
        session = seq.get("session")
        for frame in seq["frames"]:
            t0 = float(frame["timestamp"])
            waypoints = build_waypoints(track, t0)
            available = [True] * len(OFFSETS)
            if waypoints is None:
                partial = build_partial_waypoints(track, t0)
                count = 0 if partial is None else len(partial)
                available = [index < count for index in range(len(OFFSETS))]
                if count == 0:
                    waypoints = np.zeros((len(OFFSETS), 2))
                else:
                    padding = np.repeat(partial[-1:], len(OFFSETS) - count, axis=0)
                    waypoints = np.vstack([partial, padding])
                dropped["partial_coverage"] += 1
            elif not is_valid_waypoints(waypoints):
                dropped["degenerate_waypoints"] += 1
                continue
            raw_caption = frame.get("caption") or (frame.get("annotations") or {}).get("caption") or {}
            caption = canonicalize_caption(raw_caption, vocab)
            if not caption["explanation"]:
                dropped["empty_explanation"] += 1
                continue
            flags = frame.get("flags", {})
            records.append({
                "sample_id": "%s/%s/%06d" % (seq["subset"], seq["sequence"], int(frame["frame_idx"])),
                "subset": seq["subset"],
                "sequence": seq["sequence"],
                "route": route,
                "session": session,
                "frame_idx": int(frame["frame_idx"]),
                "timestamp": round(t0, 6),
                "split": None,
                "sensors": frame.get("sensors") or frame.get("files") or {},
                "caption": caption,
                "waypoints": np.round(np.asarray(waypoints, dtype=float), 4).tolist(),
                "waypoint_offsets": OFFSETS.tolist(),
                "waypoint_available": available,
                "dynamic_participants": bool(flags.get("dynamic_participants", False)),
                "weather": caption["weather"]["condition"],
                "illumination": caption["weather"]["illumination"],
                "anchor_id": None,
                "anchor_action": None,
            })
    if len(records) < max(1, int(min_horizon_success)):
        raise ValueError("no usable records after filtering: %s" % dict(dropped))
    return records, dict(dropped)


def assign_record_splits(records, sequences, ratios, seed):
    components = _union_find_components(sequences)
    frames = collections.Counter()
    for record in records:
        frames[(record["subset"], record["sequence"])] += 1
    component_frames = {
        _component_name(members): sum(frames[m] for m in members) for members in components.values()
    }
    assignment = assign_splits(component_frames, ratios=ratios, seed=seed)
    by_sequence = collections.defaultdict(list)
    for record in records:
        by_sequence[(record["subset"], record["sequence"])].append(record)
    for members in components.values():
        split = assignment[_component_name(members)]
        for member in members:
            for record in by_sequence[member]:
                record["split"] = split
    missing = [r["sample_id"] for r in records if r["split"] is None]
    if missing:
        raise ValueError("unassigned splits: %d records" % len(missing))
    return assignment, components


def attach_anchors(records, k=8, seed=0):
    train = [record for record in records if record["split"] == "train"
             and sum(record.get("waypoint_available") or [True] * len(OFFSETS)) >= 4
             and np.all(np.isfinite(np.asarray(record["waypoints"], dtype=float)))]
    if len(train) < k:
        return None, None
    trajectories = np.array([record["waypoints"] for record in train], dtype=float)
    fitted = fit_anchors(trajectories, k=k, seed=seed)
    anchors = fitted["anchors"]
    actions = fitted["actions"]
    for record in records:
        idx = nearest_anchor(record["waypoints"], anchors)
        record["anchor_id"] = int(idx)
        record["anchor_action"] = actions[idx]
    return fitted, anchors


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def _load_split_map(path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    mapping = payload.get("sequences", payload)
    if not isinstance(mapping, dict):
        raise ValueError("%s: split file must contain a sequence -> split mapping" % path)
    unknown = sorted(set(mapping.values()) - {"train", "val", "test"})
    if unknown:
        raise ValueError("%s: unknown split values %s" % (path, unknown))
    return mapping


def build_benchmark(raw_root, out_dir, vocab_path=None, version="1.0.0", seed=0,
                    ratios=(0.579, 0.200, 0.221), k_anchors=8, review_size=1200,
                    created_at=None, split_file=None):
    vocab = load_vocab(vocab_path)
    sequences = load_raw_root(raw_root)
    records, dropped = build_records(sequences, vocab)
    if split_file:
        mapping = _load_split_map(split_file)
        missing = sorted({"%s/%s" % (record["subset"], record["sequence"]) for record in records}
                         - set(mapping))
        if missing:
            raise ValueError("split file is missing %d sequences (first: %s)" % (len(missing), missing[0]))
        for record in records:
            record["split"] = mapping["%s/%s" % (record["subset"], record["sequence"])]
        assignment, components = {}, {}
    else:
        assignment, components = assign_record_splits(records, sequences, ratios, seed)
    fitted, anchors = attach_anchors(records, k=k_anchors, seed=seed)
    records.sort(key=lambda record: (record["subset"], record["sequence"], record["frame_idx"]))

    errors = []
    seen = set()
    for record in records:
        record_errors = validate_record(record, vocab)
        if record_errors:
            errors.append({"sample_id": record["sample_id"], "errors": record_errors})
        if record["sample_id"] in seen:
            errors.append({"sample_id": record["sample_id"], "errors": ["duplicate sample_id"]})
        seen.add(record["sample_id"])
    leakage = check_leakage(records)
    leakage = {key: value for key, value in leakage.items() if value}
    if errors or leakage:
        raise ValueError("validation failed: %d errors, leakage=%s" % (len(errors), leakage))

    os.makedirs(out_dir, exist_ok=True)
    data_path = os.path.join(out_dir, "uniscp-%s.jsonl" % version)
    with open(data_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

    splits_path = os.path.join(out_dir, "splits-%s.json" % version)
    write_json(splits_path, {
        "version": version,
        "seed": seed,
        "ratios": list(ratios),
        "sequences": {("%s/%s" % (record["subset"], record["sequence"])): record["split"]
                      for record in records},
        "components": dict(sorted(assignment.items())),
    })

    review_ids = [records[i]["sample_id"] for i in stratified_review_sample(records, n=review_size, seed=seed)]
    stats = benchmark_stats(records)
    stats["split_subset_matrix"] = split_subset_matrix(records)
    stats["condition_joint_classes"] = len(condition_joint_distribution(records))
    stats["dropped"] = dropped
    stats["validation_errors"] = 0

    anchors_path = os.path.join(out_dir, "anchors-%s.json" % version)
    if anchors is not None:
        write_json(anchors_path, {
            "k": int(k_anchors),
            "anchors": np.round(anchors, 5).tolist(),
            "actions": fitted["actions"],
            "inertia": fitted["inertia"],
            "offsets": OFFSETS.tolist(),
        })

    write_json(os.path.join(out_dir, "stats-%s.json" % version), stats)
    write_json(os.path.join(out_dir, "class_distributions-%s.json" % version), {
        "per_label": caption_distributions(records, vocab),
        "condition_joint": condition_joint_distribution(records),
    })
    write_json(os.path.join(out_dir, "review_sample-%s.json" % version), {
        "size": len(review_ids),
        "sample_ids": review_ids,
    })

    files = {}
    for name in sorted(os.listdir(out_dir)):
        path = os.path.join(out_dir, name)
        if os.path.isfile(path) and name.startswith(("uniscp-", "anchors-", "stats-", "class_distributions-", "review_sample-")):
            if name == "manifest-%s.json" % version:
                continue
            files[name] = {"sha256": _sha256(path), "bytes": os.path.getsize(path)}

    manifest = {
        "name": "UniSCP Benchmark",
        "version": version,
        "paper": "FusionXDrive",
        "created_at": created_at,
        "seed": seed,
        "ratios": list(ratios),
        "k_anchors": int(k_anchors),
        "waypoint_offsets": OFFSETS.tolist(),
        "vocab_sha256": _sha256(vocab_path) if vocab_path else None,
        "num_records": len(records),
        "num_sequences": stats["total_sequences"],
        "stats_file": "stats-%s.json" % version,
        "data_file": os.path.basename(data_path),
        "files": files,
        "splits_file": "splits-%s.json" % version,
        "component_assignment": dict(sorted(assignment.items())),
        "num_components": len(components),
    }
    write_json(os.path.join(out_dir, "manifest-%s.json" % version), manifest)
    return manifest


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Build the UniSCP benchmark from raw per-dataset sequences")
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--vocab", default=None)
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.579, 0.200, 0.221))
    parser.add_argument("--split-file", default=None,
                        help="reuse a sequence -> split mapping instead of re-deriving it")
    parser.add_argument("--k-anchors", type=int, default=8)
    parser.add_argument("--review-size", type=int, default=1200)
    parser.add_argument("--created-at", default=None)
    args = parser.parse_args(argv)
    manifest = build_benchmark(
        args.raw_root,
        args.out_dir,
        vocab_path=args.vocab,
        version=args.version,
        seed=args.seed,
        ratios=tuple(args.ratios),
        k_anchors=args.k_anchors,
        review_size=args.review_size,
        created_at=args.created_at,
        split_file=args.split_file,
    )
    print(json.dumps({key: manifest[key] for key in ("version", "num_records", "num_sequences", "data_file")},
                     indent=2, sort_keys=True))
    return manifest


if __name__ == "__main__":
    main()


def load_benchmark(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
