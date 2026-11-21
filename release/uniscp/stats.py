import collections


SUBSET_KEYS = ("city", "rural", "campus")


def benchmark_stats(records):
    sequences = collections.defaultdict(set)
    frames = collections.Counter()
    dynamic = 0
    split_frames = collections.Counter()
    for record in records:
        sequences[record["subset"]].add(record["sequence"])
        frames[record["subset"]] += 1
        split_frames[record["split"]] += 1
        if record.get("dynamic_participants"):
            dynamic += 1
    stats = {
        "total_sequences": sum(len(v) for v in sequences.values()),
        "total_frames": len(records),
        "frames_with_dynamic_participants": dynamic,
    }
    for subset in SUBSET_KEYS:
        stats["%s_sequences" % subset] = len(sequences.get(subset, ()))
        stats["%s_frames" % subset] = frames.get(subset, 0)
    for split in ("train", "val", "test"):
        stats["%s_frames" % split] = split_frames.get(split, 0)
    return stats


def caption_distributions(records, vocab):
    report = {}
    for vocab_key in ("weather", "illumination", "traffic_light", "traffic_sign",
                      "participant", "hazard", "drivability", "lane_keeping", "suggestion"):
        counter = collections.Counter()
        for record in records:
            caption = record["caption"]
            for top, sub, key in (
                ("weather", "condition", "weather"),
                ("weather", "illumination", "illumination"),
                ("traffic_light", "state", "traffic_light"),
                ("traffic_sign", "category", "traffic_sign"),
                ("key_participants", "primary", "participant"),
                ("hazard_region", "type", "hazard"),
                ("forward_drivability", "status", "drivability"),
                ("lane_keeping", "status", "lane_keeping"),
                ("driving_advice", "action", "suggestion"),
            ):
                if key == vocab_key:
                    value = caption.get(top, {}).get(sub)
                    if value is not None:
                        counter[value] += 1
        total = sum(counter.values())
        report[vocab_key] = {
            "counts": dict(sorted(counter.items())),
            "total": total,
            "coverage": len(counter) / len(vocab[vocab_key]) if vocab.get(vocab_key) else 0.0,
            "top_share": (counter.most_common(1)[0][1] / total) if total else 0.0,
        }
    return report


def condition_joint_distribution(records):
    counter = collections.Counter()
    for record in records:
        weather = record["caption"]["weather"]["condition"]
        illumination = record["caption"]["weather"]["illumination"]
        counter[(weather, illumination)] += 1
    return {f"{a}/{b}": count for (a, b), count in sorted(counter.items())}


def split_subset_matrix(records):
    matrix = collections.defaultdict(dict)
    for record in records:
        matrix[record["split"]].setdefault(record["subset"], 0)
        matrix[record["split"]][record["subset"]] += 1
    return {split: dict(sorted(values.items())) for split, values in sorted(matrix.items())}
