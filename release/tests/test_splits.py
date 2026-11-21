from uniscp.splits import (
    assign_splits,
    check_leakage,
    split_ratio_report,
    stratified_review_sample,
)


def test_assign_splits_keeps_groups_whole():
    frames = {"seq_%02d" % index: 100 for index in range(10)}
    assignment = assign_splits(frames, ratios=(0.7, 0.15, 0.15), seed=0)
    assert set(assignment) == set(frames)
    assert set(assignment.values()) <= {"train", "val", "test"}
    totals = {"train": 0, "val": 0, "test": 0}
    for group, split in assignment.items():
        totals[split] += frames[group]
    assert totals["train"] == 700
    assert totals["val"] + totals["test"] == 300
    assert totals["val"] > 0 and totals["test"] > 0


def test_assign_splits_deterministic_and_seed_sensitive():
    frames = {"s%02d" % index: 10 + index for index in range(12)}
    first = assign_splits(frames, seed=3)
    second = assign_splits(frames, seed=3)
    assert first == second
    variants = {tuple(sorted(assign_splits(frames, seed=seed).items())) for seed in range(6)}
    assert len(variants) > 1


def test_assign_splits_rejects_bad_ratios():
    import pytest
    with pytest.raises(ValueError):
        assign_splits({"a": 1, "b": 1, "c": 1}, ratios=(0.5, 0.5, 0.5))


def test_check_leakage_detects_shared_route():
    records = [
        {"sample_id": "a", "subset": "city", "sequence": "s1", "route": "r1", "split": "train"},
        {"sample_id": "b", "subset": "city", "sequence": "s2", "route": "r1", "split": "test"},
        {"sample_id": "c", "subset": "rural", "sequence": "s3", "route": "r1", "split": "test"},
    ]
    violations = check_leakage(records)
    assert violations["route"] == {"city/r1": ["test", "train"]}
    assert violations["sequence"] == {}


def test_stratified_sample_respects_size_and_oversampling():
    records = []
    for index in range(40):
        weather = ["sunny", "foggy", "foggy", "snowy"][index % 4]
        illumination = ["day", "night", "day", "night"][index % 4]
        records.append({
            "sample_id": "s%02d" % index,
            "subset": ["city", "rural", "campus"][index % 3],
            "weather": weather,
            "illumination": illumination,
            "condition": "%s/%s" % (weather, illumination),
        })
    picked = stratified_review_sample(records, n=6, oversample={"fog": 3, "snow": 2, "night": 4}, seed=0)
    assert len(picked) >= 6
    assert len({records[i]["sample_id"] for i in picked}) == len(picked)
    weathers = [records[i]["weather"] for i in picked]
    assert weathers.count("foggy") >= 3
    assert weathers.count("snowy") >= 2
    assert sum(1 for i in picked if records[i]["illumination"] == "night") >= 4


def test_split_ratio_report():
    records = [
        {"split": "train", "subset": "city"},
        {"split": "train", "subset": "rural"},
        {"split": "test", "subset": "city"},
    ]
    report = split_ratio_report(records)
    assert report["train/city"] == 1
    assert report["train/rural"] == 1
    assert report["test/city"] == 1
