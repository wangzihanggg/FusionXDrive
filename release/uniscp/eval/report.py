from .caption import caption_report, rouge_l
from .normalize import canonicalize_caption, caption_to_text
from .planning import planning_report


def pair_records(gt_records, pred_records):
    by_id = {}
    for record in pred_records:
        sample_id = record.get("sample_id")
        if sample_id is None:
            raise ValueError("prediction record missing sample_id")
        if sample_id in by_id:
            raise ValueError("duplicate prediction for %s" % sample_id)
        by_id[sample_id] = record
    paired_gt, paired_pred = [], []
    missing = []
    for record in gt_records:
        sample_id = record["sample_id"]
        if sample_id not in by_id:
            missing.append(sample_id)
            continue
        paired_gt.append(record)
        paired_pred.append(by_id[sample_id])
    if missing:
        raise ValueError("%d ground-truth samples have no prediction (first: %s)" % (len(missing), missing[0]))
    return paired_gt, paired_pred


def evaluate(gt_records, pred_records, tau=0.70, thresholds=None, embed_fn=None, use_bertscore=False, dt=0.5):
    gt_records, pred_records = pair_records(gt_records, pred_records)
    rouge_scores = [
        rouge_l(caption_to_text(gt["caption"]), caption_to_text(canonicalize_caption(pred["caption"])))
        for gt, pred in zip(gt_records, pred_records)
    ]
    caption = caption_report(gt_records, pred_records, embed_fn=embed_fn, use_bertscore=use_bertscore)
    planning, errors = planning_report(gt_records, pred_records, rouge_scores=rouge_scores, tau=tau,
                                       thresholds=thresholds, dt=dt)
    summary = {
        "num_samples": len(gt_records),
        "captioning": {key: value for key, value in caption.items() if key != "field_accuracy_per_field"},
        "field_accuracy_per_field": caption["field_accuracy_per_field"],
        "planning": planning,
        "joint": {
            "ADE@tau": planning.get("ADE@tau"),
            "tau": tau,
            "pearson_r": planning.get("pearson_r"),
        },
    }
    per_subset = {}
    subsets = sorted({record["subset"] for record in gt_records})
    for subset in subsets:
        indices = [index for index, record in enumerate(gt_records) if record["subset"] == subset]
        sub_gt = [gt_records[index] for index in indices]
        sub_pred = [pred_records[index] for index in indices]
        sub_rouge = [rouge_scores[index] for index in indices]
        sub_caption = caption_report(sub_gt, sub_pred, embed_fn=embed_fn, use_bertscore=use_bertscore)
        sub_planning, _ = planning_report(sub_gt, sub_pred, rouge_scores=sub_rouge, tau=tau,
                                         thresholds=thresholds, dt=dt)
        per_subset[subset] = {
            "num_samples": len(indices),
            "captioning": {key: value for key, value in sub_caption.items() if key != "field_accuracy_per_field"},
            "planning": sub_planning,
        }
    return {
        "summary": summary,
        "per_subset": per_subset,
        "per_sample": [
            {
                "sample_id": gt["sample_id"],
                "subset": gt["subset"],
                "ade": errors[index],
                "rouge_l": rouge_scores[index],
            }
            for index, gt in enumerate(gt_records)
        ],
    }


def format_table(report):
    rows = []
    header = ("set", "n", "B-4", "METEOR", "R-L", "CIDEr", "Field Acc.", "ADE", "FDE", "Comfort", "r")
    rows.append(header)
    summary = report["summary"]
    rows.append(_row("all", summary))
    for subset, payload in sorted(report["per_subset"].items()):
        rows.append(_row(subset, payload))
    widths = [max(len(str(row[column])) for row in rows) for column in range(len(header))]
    lines = []
    for index, row in enumerate(rows):
        lines.append(" | ".join(str(value).ljust(widths[column]) for column, value in enumerate(row)))
        if index == 0:
            lines.append("-+-".join("-" * width for width in widths))
    return "\n".join(lines)


def _fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, float):
        return ("%." + str(digits) + "f") % value
    return str(value)


def _row(name, payload):
    caption = payload["captioning"]
    planning = payload["planning"]
    return (
        name,
        payload.get("num_samples", "-"),
        _fmt(caption.get("BLEU-4")),
        _fmt(caption.get("METEOR")),
        _fmt(caption.get("ROUGE-L")),
        _fmt(caption.get("CIDEr")),
        _fmt(caption.get("Field Accuracy")),
        _fmt(planning.get("ADE")),
        _fmt(planning.get("FDE")),
        _fmt(planning.get("Comfort")),
        _fmt(planning.get("pearson_r")),
    )
