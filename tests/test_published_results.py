"""Reconcile published benchmark counts with checked-in per-question decisions."""
import csv
import json
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path(__file__).resolve().parents[1] / "evals"


def records(name):
    with (ROOT / f"{name}-decisions.csv").open(encoding="utf-8") as source:
        return list(csv.DictReader(source))


def test_external_samples_are_distinct():
    first = {r["question_id"] for r in records("semantic")}
    second = {r["question_id"] for r in records("hybrid")}
    third = {r["id"] for r in records("search") if r["split"] != "runbooks"}
    assert (len(first), len(second), len(third)) == (1000, 1000, 120)
    assert len(first | second | third) == 2120


@pytest.mark.parametrize("suite,mode,retained,declined,exact", [
    ("semantic", "local", 473, 29, None),
    ("semantic", "semantic", 455, 407, 395),
    ("hybrid", "local", 476, 36, None),
    ("hybrid", "semantic", 449, 408, 395),
    ("hybrid", "hybrid", 441, 412, 386),
])
def test_generator_counts(suite, mode, retained, declined, exact):
    rows = records(suite)
    supported = [r for r in rows if r["supported"] == "1"]
    unsupported = [r for r in rows if r["supported"] == "0"]
    assert len(rows) == 1000 and len(supported) == len(unsupported) == 500
    assert sum(int(r[mode + "_answered"]) for r in supported) == retained
    assert sum(1 - int(r[mode + "_answered"]) for r in unsupported) == declined
    if exact is not None:
        assert sum(int(r[mode + "_exact"]) for r in supported) == exact


@pytest.mark.parametrize("split", ["test", "calibration", "runbooks"])
def test_search_report(split):
    summary = json.loads((ROOT / "search-summary.json").read_text())
    published = summary["reports"][split]
    rows = [r for r in records("search") if r["split"] == split]
    positives = [r for r in rows if r["required"]]
    negatives = [r for r in rows if not r["required"]]
    for r in rows:
        assert int(r["gate_blocked"]) == (not r["top_logit"] or float(r["top_logit"]) < summary["threshold"])
    assert published["gate"] == dict(positive=len(positives), negative=len(negatives),
                                     positive_blocked=sum(int(r["gate_blocked"]) for r in positives),
                                     negative_blocked=sum(int(r["gate_blocked"]) for r in negatives))
    for name in ("local", "dense", "fusion", "rerank"):
        recalls, ranks = [], []
        for row in positives:
            expected = set(row["required"].split())
            actual = row[name + "_top5"].split()
            recalls.append(len(expected.intersection(actual)) / len(expected))
            ranks.append(next((1 / i for i, doc in enumerate(actual, 1) if doc in expected), 0))
        assert published[name]["first"] == ranks.count(1)
        assert published[name]["recall"] == pytest.approx(mean(recalls))
        assert published[name]["mrr"] == pytest.approx(mean(ranks))
