import collections


def cohen_kappa(labels_a, labels_b, categories=None):
    if len(labels_a) != len(labels_b):
        raise ValueError("label lists must have equal length")
    if not labels_a:
        raise ValueError("empty label lists")
    if categories is None:
        categories = sorted(set(labels_a) | set(labels_b))
    n = float(len(labels_a))
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    count_a = collections.Counter(labels_a)
    count_b = collections.Counter(labels_b)
    expected = sum((count_a[c] / n) * (count_b[c] / n) for c in categories)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def correction_rate(records_before, records_after, fields):
    changed = total = 0
    for before, after in zip(records_before, records_after):
        for field in fields:
            value_before = _get(before, field)
            value_after = _get(after, field)
            if value_before is None:
                continue
            total += 1
            if value_before != value_after:
                changed += 1
    return {"corrected": changed, "total": total, "rate": (changed / total) if total else 0.0}


def class_distribution(records, field):
    counter = collections.Counter()
    for record in records:
        value = _get(record, field)
        if value is not None:
            counter[str(value)] += 1
    total = sum(counter.values())
    return {
        "counts": dict(sorted(counter.items(), key=lambda item: (-item[1], item[0]))),
        "total": total,
        "top_share": (counter.most_common(1)[0][1] / total) if total else 0.0,
        "num_classes": len(counter),
    }


def per_field_agreement(records_a, records_b, fields):
    report = {}
    for field in fields:
        pairs = [(_get(a, field), _get(b, field)) for a, b in zip(records_a, records_b)]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        if not pairs:
            continue
        labels_a = [x for x, _ in pairs]
        labels_b = [y for _, y in pairs]
        report[field] = {
            "kappa": cohen_kappa(labels_a, labels_b),
            "agreement": sum(1 for x, y in pairs if x == y) / len(pairs),
            "n": len(pairs),
        }
    values = [entry["kappa"] for entry in report.values()]
    report["pooled_kappa"] = (sum(values) / len(values)) if values else 0.0
    return report


def _get(record, field):
    node = record
    for part in field.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node
