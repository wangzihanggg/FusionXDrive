import collections
import random


def assign_splits(group_frames, ratios=(0.70, 0.15, 0.15), seed=0, names=("train", "val", "test")):
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("ratios must sum to 1")
    groups = sorted(group_frames)
    if len(groups) < len(names):
        raise ValueError("not enough groups for %d splits" % len(names))
    rng = random.Random(seed)
    rng.shuffle(groups)
    total = float(sum(group_frames.values()))
    targets = [total * r for r in ratios]
    filled = [0.0] * len(names)
    assignment = {}
    for group in groups:
        deficit = [targets[i] - filled[i] for i in range(len(names))]
        idx = max(range(len(names)), key=lambda i: deficit[i])
        assignment[group] = names[idx]
        filled[idx] += group_frames[group]
    return assignment


def check_leakage(records, keys=("sequence", "route", "session")):
    violations = {}
    for key in keys:
        seen = collections.defaultdict(set)
        for record in records:
            value = record.get(key)
            if value is None:
                continue
            seen[(record.get("subset"), value)].add(record.get("split"))
        leaked = {
            "%s/%s" % (subset, value) if subset else str(value): sorted(s for s in splits if s)
            for (subset, value), splits in seen.items()
            if len(splits) > 1
        }
        violations[key] = leaked
    return violations


def stratified_review_sample(records, n=1200, oversample=None, seed=0, strata=("subset", "illumination")):
    oversample = oversample or {"fog": 100, "snow": 100, "night": 100}
    rng = random.Random(seed)
    buckets = collections.defaultdict(list)
    for index, record in enumerate(records):
        key = tuple(str(record.get(name, "unknown")) for name in strata)
        buckets[key].append(index)
    chosen = []
    for key in sorted(buckets):
        chosen.extend(buckets[key])
    rng.shuffle(chosen)
    picked = chosen[:n]
    for token in ("fog", "snow"):
        need = oversample.get(token, 0)
        have = sum(1 for i in picked if token in str(records[i].get("weather", "")).lower())
        if have < need:
            extra = [i for i in chosen if i not in picked and token in str(records[i].get("weather", "")).lower()]
            picked.extend(extra[: need - have])
    need_night = oversample.get("night", 0)
    have_night = sum(1 for i in picked if "night" in str(records[i].get("illumination", "")).lower())
    if have_night < need_night:
        extra = [i for i in chosen if i not in picked and "night" in str(records[i].get("illumination", "")).lower()]
        picked.extend(extra[: need_night - have_night])
    return sorted(picked)


def split_ratio_report(records):
    counts = collections.Counter((record.get("split"), record.get("subset")) for record in records)
    return {f"{split}/{subset}" if subset else str(split): count for (split, subset), count in sorted(counts.items())}
