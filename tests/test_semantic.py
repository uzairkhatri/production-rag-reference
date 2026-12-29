import os
from types import SimpleNamespace

import pytest

from app.factory import build_generator
from app.ingestion import Chunk
from app.retrieval import Hit
from app.semantic import SemanticGenerator, best_span
from scripts.semantic_eval import evaluate, sample, scores


def hit(key, text, score=1):
    return Hit(Chunk(key, key, "Example", "local", text), score)


def fake(score):
    model = SemanticGenerator.__new__(SemanticGenerator)
    model.tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=text.split()))
    model.score = score
    return model


def test_only_context_offsets_can_win():
    encoding = SimpleNamespace(sequence_ids=[None, 0, None, 1, 1, None],
                               offsets=[(0, 0), (0, 1), (0, 0), (0, 3), (4, 8), (0, 0)])
    assert best_span("New York", encoding, [1, 500, 0, 8, 0, 0],
                     [1, 500, 0, 0, 6, 999]) == (12, "New York")
    assert best_span("New York", encoding, [1] * 6, [1] * 6) == (0, "")


def test_best_source_only_and_word_limit():
    calls = []

    def score(question, text):
        calls.append(text)
        return len(text), text

    hits = [hit("zero", "unrelated", 0), hit("a", "one"), hit("b", "second answer hidden")]
    result = fake(score).generate("Which?", hits, 3)
    assert calls == ["one", "second answer"]
    assert result.text == "second answer" and result.used == (hits[2],)


@pytest.mark.parametrize("score", [(0, "Paris"), (9, "invented"), (-1, "Paris")])
def test_null_and_absent_spans_have_no_citations(score):
    result = fake(lambda *_: score).generate("Where?", [hit("a", "Paris")], 5)
    assert not result.used and result.evidence_reason == "semantic_null"


def test_long_questions_and_empty_hits_never_call_model():
    model = fake(lambda *_: pytest.fail("unexpected inference"))
    assert not model.generate("x " * 150, [hit("a", "yes")], 1).used
    assert not model.generate("what", [], 10).used


def test_semantic_requires_explicit_directory(monkeypatch):
    monkeypatch.setenv("RAG_GENERATOR_PROVIDER", "semantic")
    monkeypatch.delenv("RAG_QA_MODEL_DIR", raising=False)
    with pytest.raises(RuntimeError, match="RAG_QA_MODEL_DIR"):
        build_generator()


def test_balanced_sample_excludes_whole_previous_paragraph():
    def question(key, answer):
        return dict(id=key, question="Which?", is_impossible=not answer,
                    answers=[dict(text="Paris")] if answer else [])

    previous = dict(data=[dict(id="old", context="Earlier")])
    data = dict(data=[dict(paragraphs=[
        dict(context="Earlier", qas=[question("other", True)]),
        dict(context="Changed", qas=[question("old", True), question("sibling", False)]),
        dict(context="Paris", qas=[question("a", True), question("b", False)])])])
    rows = sample(data, previous, 1)
    assert {r[0] for r in rows} == {"a", "b"}
    with pytest.raises(ValueError):
        sample(data, previous, 2)
    report = evaluate(fake(lambda *_: (1, "Paris")), rows)
    assert report["retained"] == report["exact"] == 1
    assert report["declined"] == 0


def test_normalized_scores():
    assert scores("The city.", ["town", "city"]) == (1, 1)
    assert scores("New York", ["York"]) == (0, pytest.approx(2 / 3))


@pytest.mark.skipif(not os.getenv("RAG_QA_MODEL_DIR"), reason="optional model files absent")
def test_real_qa_provider(monkeypatch):
    monkeypatch.setenv("RAG_GENERATOR_PROVIDER", "semantic")
    model = build_generator()
    hits = [hit("a", "The capital of France is Paris.")]
    assert model.generate("What is the capital of France?", hits, 20).text == "Paris"
    assert not model.generate("What is the capital of Greece?", hits, 20).used
