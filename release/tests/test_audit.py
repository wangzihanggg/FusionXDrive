import pytest

from uniscp.audit import (
    class_distribution,
    cohen_kappa,
    correction_rate,
    per_field_agreement,
)


def test_cohen_kappa_perfect_agreement():
    labels = ["a", "b", "c", "a"]
    assert cohen_kappa(labels, labels) == pytest.approx(1.0)


def test_cohen_kappa_known_value():
    rater_a = [1] * 25 + [2] * 25
    rater_b = [1] * 20 + [2] * 5 + [1] * 5 + [2] * 20
    assert cohen_kappa(rater_a, rater_b) == pytest.approx(0.6)


def test_cohen_kappa_rejects_bad_input():
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_correction_rate():
    before = [{"a": {"b": "x"}}, {"a": {"b": "y"}}]
    after = [{"a": {"b": "x"}}, {"a": {"b": "z"}}]
    report = correction_rate(before, after, ["a.b"])
    assert report == {"corrected": 1, "total": 2, "rate": 0.5}


def test_class_distribution_reports_long_tail():
    records = [{"d": {"action": "go straight"}}] * 7 + [{"d": {"action": "stop"}}] * 3
    report = class_distribution(records, "d.action")
    assert report["total"] == 10
    assert report["num_classes"] == 2
    assert report["top_share"] == pytest.approx(0.7)
    assert report["counts"]["go straight"] == 7


def test_per_field_agreement_pooled_kappa():
    records_a = [{"f": {"x": "a"}}, {"f": {"x": "b"}}]
    records_b = [{"f": {"x": "a"}}, {"f": {"x": "b"}}]
    report = per_field_agreement(records_a, records_b, ["f.x"])
    assert report["f.x"]["kappa"] == pytest.approx(1.0)
    assert report["f.x"]["agreement"] == 1.0
    assert report["pooled_kappa"] == pytest.approx(1.0)
