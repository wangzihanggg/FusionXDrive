import json

import pytest

from uniscp.eval.cli import load_predictions, main
from uniscp.eval.report import evaluate, format_table

from conftest import make_records


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return str(path)


def _perfect(tmp_path):
    gt = make_records(count=4, subsets=("city", "rural"))
    pred = make_records(count=4, subsets=("city", "rural"))
    gt_path = _write_jsonl(tmp_path / "gt.jsonl", gt)
    pred_path = _write_jsonl(tmp_path / "pred.jsonl", pred)
    return gt, pred, gt_path, pred_path


def test_evaluate_perfect_predictions(tmp_path):
    gt, pred, _, _ = _perfect(tmp_path)
    report = evaluate(gt, pred)
    summary = report["summary"]
    assert summary["num_samples"] == 4
    assert summary["captioning"]["BLEU-4"] == pytest.approx(1.0)
    assert summary["captioning"]["Field Accuracy"] == pytest.approx(1.0)
    assert summary["captioning"]["CIDEr"] == pytest.approx(10.0, abs=1e-6)
    assert summary["planning"]["ADE"] == pytest.approx(0.0)
    assert summary["joint"]["ADE@tau"] == pytest.approx(0.0)
    assert summary["joint"]["tau"] == pytest.approx(0.70)
    assert set(report["per_subset"]) == {"city", "rural"}
    assert len(report["per_sample"]) == 4
    assert "all" in format_table(report)


def test_evaluate_degrades_with_wrong_predictions(tmp_path):
    gt, pred, _, _ = _perfect(tmp_path)
    pred[0]["caption"]["driving_advice"]["action"] = "stop"
    pred[0]["waypoints"] = [[10.0 * step, 0.0] for step in range(1, 9)]
    report = evaluate(gt, pred)
    assert report["summary"]["planning"]["ADE"] > 0.0
    assert report["summary"]["captioning"]["Field Accuracy"] < 1.0


def test_evaluate_rejects_missing_predictions(tmp_path):
    gt, pred, _, _ = _perfect(tmp_path)
    with pytest.raises(ValueError):
        evaluate(gt, pred[:3])


def test_load_predictions_formats(tmp_path):
    records = make_records(count=2)
    path = _write_jsonl(tmp_path / "pred.jsonl", records)
    assert len(load_predictions(path)) == 2
    list_path = tmp_path / "pred.json"
    list_path.write_text(json.dumps(records), encoding="utf-8")
    assert len(load_predictions(str(list_path))) == 2
    broken = tmp_path / "broken.jsonl"
    broken.write_text(json.dumps({"sample_id": "x", "caption": {}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_predictions(str(broken))


def test_cli_writes_report(tmp_path, capsys):
    gt, pred, gt_path, pred_path = _perfect(tmp_path)
    out_path = tmp_path / "report.json"
    report = main(["--gt", gt_path, "--pred", pred_path, "--out", str(out_path)])
    assert report["summary"]["num_samples"] == 4
    payload = json.loads(out_path.read_text())
    assert payload["summary"]["captioning"]["BLEU-1"] == pytest.approx(1.0)
    printed = capsys.readouterr().out
    assert "Field Acc." in printed
