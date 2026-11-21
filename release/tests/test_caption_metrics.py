import pytest

from uniscp.eval.caption import (
    cider,
    corpus_bleu,
    field_accuracy,
    meteor,
    ngram_counts,
    rouge_l,
)
from uniscp.eval.normalize import canonicalize_caption
from uniscp.vocab import VOCAB, nearest_entry

from conftest import make_records


def test_ngram_counts():
    counts = ngram_counts(["a", "b", "a"], 2)
    assert counts[("a", "b")] == 1
    assert counts[("b", "a")] == 1
    assert counts[("a", "a")] == 0


def test_bleu_perfect_match_is_one():
    reference = "the road ahead is clear and the light is green"
    scores = corpus_bleu([reference], [reference])
    for order in range(1, 5):
        assert scores["BLEU-%d" % order] == pytest.approx(1.0)


def test_bleu_is_monotone_in_overlap():
    reference = "the road ahead is clear and the light is green"
    close = corpus_bleu([reference], ["the road ahead is clear and the light is red"])["BLEU-4"]
    far = corpus_bleu([reference], ["a cyclist crosses from the right"])["BLEU-4"]
    assert close > far


def test_bleu_brevity_penalty():
    reference = "one two three four five six"
    scores = corpus_bleu([reference], ["one two"])
    assert scores["BLEU-1"] > scores["BLEU-4"]
    assert scores["BLEU-4"] < 1.0


def test_meteor_perfect_and_partial():
    reference = "the road ahead is clear and the light is green"
    assert meteor(reference, reference) > 0.95
    partial = meteor(reference, "the road is clear")
    assert 0.0 < partial < 0.95
    assert meteor(reference, "cat dog") == 0.0


def test_rouge_l_known_value():
    assert rouge_l("a b c d", "a b c d") == pytest.approx(1.0)
    score = rouge_l("a b c d", "a c")
    assert score == pytest.approx((1 + 1.44) * 1.0 * 0.5 / (0.5 + 1.44), abs=1e-6)
    assert rouge_l("a b", "c d") == 0.0


def test_cider_identical_is_max_and_orders_by_overlap():
    reference = "the road ahead is clear and the light is green"
    assert cider([[reference]], [reference]) == pytest.approx(10.0, abs=1e-6)
    close = cider([[reference]], ["the road ahead is clear and the light is red"])
    far = cider([[reference]], ["a cyclist crosses from the right"])
    assert close > far


def test_field_accuracy_macro_over_eight_fields():
    gt = make_records(count=2)
    pred = make_records(count=2)
    report = field_accuracy([record["caption"] for record in gt], [record["caption"] for record in pred])
    assert report["macro"] == pytest.approx(1.0)
    assert len(report["per_field"]) == 8
    assert all(entry["total"] == 2 for entry in report["per_field"].values())

    pred[0]["caption"]["driving_advice"]["action"] = "stop"
    report = field_accuracy([record["caption"] for record in gt], [record["caption"] for record in pred])
    assert report["per_field"]["driving_advice"]["correct"] == 1
    assert report["macro"] == pytest.approx(15.0 / 16.0)


def test_condition_field_requires_both_labels():
    gt = make_records(count=1)
    pred = make_records(count=1)
    pred[0]["caption"]["weather"]["illumination"] = "night"
    report = field_accuracy([record["caption"] for record in gt], [record["caption"] for record in pred])
    assert report["per_field"]["condition"]["correct"] == 0
    assert report["per_field"]["traffic_light"]["correct"] == 1


def test_nearest_entry_maps_aliases():
    assert nearest_entry("clear sky", VOCAB["weather"]) == "sunny"
    assert nearest_entry("dark", VOCAB["illumination"]) == "night"
    assert nearest_entry("green light", VOCAB["traffic_light"]) == "green"
    assert nearest_entry("roadwork", VOCAB["hazard"]) == "construction"
    assert nearest_entry("continue straight", VOCAB["suggestion"]) == "go straight"
    assert nearest_entry("speed limit sign", VOCAB["traffic_sign"]) == "speed_limit"


def test_canonicalize_caption_maps_free_text():
    caption = {
        "weather": {"condition": "clear sky", "illumination": "dark"},
        "traffic_light": {"state": "green light"},
        "traffic_sign": {"category": "speed limit sign"},
        "key_participants": {"primary": "sedan"},
        "hazard_region": {"type": "roadwork"},
        "forward_drivability": {"status": "clear"},
        "lane_keeping": {"status": "in lane"},
        "driving_advice": {"action": "continue straight"},
        "explanation": "clear road",
    }
    canonical = canonicalize_caption(caption)
    assert canonical["weather"] == {"condition": "sunny", "illumination": "night"}
    assert canonical["traffic_light"]["state"] == "green"
    assert canonical["key_participants"]["primary"] == "car"
    assert canonical["hazard_region"]["type"] == "construction"
    assert canonical["forward_drivability"]["status"] == "free"
    assert canonical["lane_keeping"]["status"] == "centered"
    assert canonical["driving_advice"]["action"] == "go straight"
    assert canonical["explanation"] == "clear road"
