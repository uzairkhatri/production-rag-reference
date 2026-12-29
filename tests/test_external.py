from copy import deepcopy

import pytest

from scripts.check_external import measure, subject_match


def fixture():
    return {"data": [
        {"id": "1", "question": "Who built the tower?", "context": "Lena built the tower.",
         "answers": {"text": ["Lena"]}},
        {"id": "2", "question": "When did the harbor reopen?", "context": "Lena built the tower.",
         "answers": {"text": []}},
    ]}


def test_external_refusals_use_supplied_context_and_keep_labels_separate():
    sample = fixture()
    assert measure(sample)["retained"] == 1
    assert measure(sample)["rejected"] == 0
    report = measure(sample, overlap=True)
    assert report["retained"] == report["rejected"] == 1
    swapped = deepcopy(sample)
    first, second = swapped["data"]
    first["answers"], second["answers"] = second["answers"], first["answers"]
    assert [r["declined"] for r in measure(swapped, True)["cases"]] == [False, True]


def test_window_applies_before_overlap():
    assert not subject_match("Who built the tower?", "noise " * 700 + "Lena built the tower.")


def test_one_class_duplicate_and_invalid_answers_rejected():
    sample = fixture()
    with pytest.raises(ValueError):
        measure({"data": sample["data"][:1]})
    sample["data"][1]["id"] = "1"
    with pytest.raises(ValueError):
        measure(sample)
    sample = fixture()
    sample["data"][0]["answers"]["text"] = "Lena"
    with pytest.raises(ValueError):
        measure(sample)
