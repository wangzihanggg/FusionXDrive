import argparse
import json
import sys

from ..build import load_benchmark
from .report import evaluate, format_table


def load_predictions(path):
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        content = handle.read().strip()
    if not content:
        raise ValueError("empty prediction file: %s" % path)
    if content.startswith("["):
        payload = json.loads(content)
        if not isinstance(payload, list):
            raise ValueError("prediction JSON must be a list or JSONL")
        records.extend(payload)
    else:
        for line in content.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))
    for record in records:
        if "caption" not in record:
            raise ValueError("prediction %r missing caption" % record.get("sample_id"))
        if "waypoints" not in record and "trajectories" not in record:
            raise ValueError("prediction %r missing waypoints" % record.get("sample_id"))
    return records


def _bert_embedder():
    try:
        from bert_score import BERTScorer
    except Exception as error:
        print("BERTScore unavailable, skipping: %s" % error, file=sys.stderr)
        return None
    scorer = BERTScorer(lang="en", rescale_with_baseline=False)

    def encode(text):
        return scorer.encode([text])[0].tolist()

    return encode


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate UniSCP captioning and planning predictions")
    parser.add_argument("--gt", required=True, help="ground-truth benchmark JSONL")
    parser.add_argument("--pred", required=True, help="prediction JSONL (or JSON list)")
    parser.add_argument("--out", default="report.json", help="output report path")
    parser.add_argument("--tau", type=float, default=0.70, help="ROUGE-L threshold for ADE@tau")
    parser.add_argument("--lateral-accel", type=float, default=4.0)
    parser.add_argument("--jerk", type=float, default=5.0)
    parser.add_argument("--curvature", type=float, default=0.3)
    parser.add_argument("--bertscore", action="store_true", help="compute BERTScore when bert_score is installed")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    embed_fn = _bert_embedder() if args.bertscore else None

    thresholds = {
        "lateral_accel": args.lateral_accel,
        "longitudinal_jerk": args.jerk,
        "curvature": args.curvature,
    }
    gt_records = load_benchmark(args.gt)
    pred_records = load_predictions(args.pred)
    report = evaluate(gt_records, pred_records, tau=args.tau, thresholds=thresholds,
                      embed_fn=embed_fn, use_bertscore=bool(embed_fn and args.bertscore))
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    if not args.quiet:
        print(format_table(report))
        print("\nreport written to %s" % args.out)
    return report


if __name__ == "__main__":
    main()
