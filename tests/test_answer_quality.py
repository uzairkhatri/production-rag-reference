from pathlib import Path
import pytest
from app.generation import Generated, ExtractiveGenerator
from app.ingestion import Chunk
from app.retrieval import Hit
from scripts.run_eval import main

ROOT = Path(__file__).resolve().parents[1] / "evals"


@pytest.mark.parametrize("prefix", ["", "evidence-"])
def test_wrong_answer_fails_even_with_original_citations(prefix, monkeypatch, capsys):
    original = ExtractiveGenerator.generate

    def corrupt(self, *args):
        r = original(self, *args)
        return Generated("The answer is banana.", r.used, r.evidence_reason) if r.used else r

    monkeypatch.setattr(ExtractiveGenerator, "generate", corrupt)
    args = [item for name in ("corpus", "dataset", "baseline")
            for item in ("--" + name, str(ROOT / (prefix + name + ".json")))]
    assert main(args) == 1
    assert "answer_content" in capsys.readouterr().out


@pytest.mark.parametrize("question,positive", [
    ("Who founded the Orion service?", "Maya Khan founded the Orion service."),
    ("Where is the Orion service headquartered?", "The Orion service is headquartered in Dubai."),
    ("When was the Orion service launched?", "The Orion service was launched in 2021."),
])
def test_unrelated_and_supported_facts(question, positive):
    def generate(text):
        hit = Hit(Chunk("c", "d", "Orion", "", text), 1)
        return ExtractiveGenerator().generate(question, [hit], 100)

    assert not generate("The Orion service is available on weekdays.").used
    assert generate(positive).text == positive


def test_action_aliases_and_independent_source_checks():
    from app.answer_quality import answer_failures
    first = Hit(Chunk("1", "retry", "", "", "Limit retries."), 1)
    second = Hit(Chunk("2", "trace", "", "", "Record the trace."), 1)
    hits = [first, second]
    requirements = {"retry": [["limit retries", "bound attempts"]],
                    "trace": [["record the trace", "log the trace"]]}
    text = "Bound attempts and log the trace."
    assert not answer_failures(Generated(text, tuple(hits)), requirements, hits)
    assert answer_failures(Generated("Limit retries.", tuple(hits)), requirements, hits) == [
        "answer_content:trace:record the trace"]
    assert answer_failures(Generated(text, (second,)), requirements, hits) == [
        "answer_source:retry:limit retries"]
    forged = Hit(Chunk("1", "retry", "", "", second.chunk.text), 1)
    assert answer_failures(Generated(text, (forged, second)), requirements, hits)


def test_decimal_amount_cannot_match_other_price():
    from app.answer_quality import contains
    assert contains("It costs $2.50 per request", ["USD 2.50 per request"])
    assert not contains("It costs $12.50 per request", ["USD 2.50 per request"])


def test_bundled_coverage():
    import json
    for prefix in ("", "evidence-"):
        cases = json.loads((ROOT / f"{prefix}dataset.json").read_text())["cases"]
        for row in cases:
            assert set(row.get("requirements", {})) == set(row["relevant_document_ids"])
