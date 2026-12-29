import os

import pytest
from fastapi.testclient import TestClient

from app import service
from app.evidence import ABSTENTION
from app.factory import build_generator
from app.generation import Generated
from app.hybrid import HybridGenerator
from app.ingestion import Chunk
from app.main import app
from app.retrieval import Hit, InMemoryHybridRetriever
from scripts.hybrid_eval import fresh_rows
from scripts.check_runbooks import check


class QA:
    def generate(self, question, hits, budget):
        if "capital" in question and "France" in question:
            for hit in hits:
                if "Paris" in hit.chunk.text:
                    return Generated("Paris", (hit,), "semantic_span")
        return Generated(ABSTENTION, (), "semantic_null")


def hit(key, text, score=1):
    return Hit(Chunk(key, key, key, "local", text), score)


FIRST = hit("backup", "Create daily backups using the scheduler.")
SECOND = hit("restore", "Verify restored files against the original manifest.")
PAIR = "How should we create daily backups and how should we verify restored files?"


def test_two_sources_reversed_input_order():
    result = HybridGenerator(QA()).generate(PAIR, [SECOND, FIRST], 100)
    assert result.text == f"[1] {FIRST.chunk.text}\n[2] {SECOND.chunk.text}"
    assert [h.chunk.id for h in result.used] == ["backup", "restore"]


@pytest.mark.parametrize("hits,budget", [([FIRST], 100), ([SECOND], 100),
                                         ([FIRST, SECOND], 9), ([FIRST, SECOND], 0)])
def test_partial_procedures_refuse_without_citations(hits, budget):
    result = HybridGenerator(QA()).generate(PAIR, hits, budget)
    assert result.text == ABSTENTION and not result.used


def test_no_fallback_from_missing_fact():
    result = HybridGenerator(QA()).generate("What is the capital of Greece?", [FIRST], 100)
    assert result.evidence_reason == "semantic_null"
    assert not result.used


def test_same_chunk_cited_once():
    source = hit("both", FIRST.chunk.text + " " + SECOND.chunk.text)
    result = HybridGenerator(QA()).generate(PAIR, [source], 100)
    assert len(result.used) == 1 and result.text.count("[1]") == 2


def test_background_cannot_authorize_unrelated_instructions():
    question = "We create daily backups. How should we export passwords?"
    assert not HybridGenerator(QA()).generate(question, [FIRST], 100).used


def test_limits():
    model = HybridGenerator(QA())
    assert not model.generate(PAIR * 50, [FIRST], 100).used
    assert not model.generate("what a and how b and which c and what d", [FIRST], 100).used
    assert not model.generate("How should we create daily backups?",
                              [hit("zero", FIRST.chunk.text, 0)], 100).used


def test_api_mixed_question_and_abstention(monkeypatch):
    monkeypatch.setattr(service, "retriever", InMemoryHybridRetriever())
    monkeypatch.setattr(service, "generator", HybridGenerator(QA()))
    with TestClient(app) as client:
        for key, text in [("city", "The capital of France is Paris."), ("backup", FIRST.chunk.text)]:
            assert client.post("/documents", json=dict(id=key, text=text, title=key,
                                                       source="local")).status_code == 201
        query = "What is the capital of France and how should we create daily backups?"
        row = client.post("/query", json={"question": query}).json()
        assert [c["document_id"] for c in row["citations"]] == ["city", "backup"]
        assert row["answer"].startswith("[1] Paris")
        missing = client.post("/query", json={"question": query.replace("France", "Greece")}).json()
        assert missing["answer"] == ABSTENTION and missing["citations"] == []


def test_previous_paragraphs_excluded_even_when_repeated():
    def pair(prefix):
        return [dict(id=prefix + str(i), question="Test?", answers=[dict(text="ok")] * i,
                     is_impossible=not i) for i in (0, 1)]

    data = {"data": [{"paragraphs": [dict(context="old", qas=pair("a")),
                                      dict(context=" old ", qas=pair("b")),
                                      dict(context="fresh", qas=pair("c"))]}]}
    assert {x[2] for x in fresh_rows(data, {"data": []}, {"a0"}, 1)} == {"fresh"}
    with pytest.raises(ValueError):
        fresh_rows(data, {"data": []}, {"missing"}, 1)


def test_runbook_multi_source_requirements():
    rows = [r for r in check(HybridGenerator(QA()), "") if len(r["required"]) > 1]
    assert len(rows) == 2
    for row in rows:
        assert set(row["required"]) == set(row["sources"])
        assert "[1]" in row["text"] and "[2]" in row["text"]


@pytest.mark.skipif(not os.getenv("RAG_QA_MODEL_DIR"), reason="optional model files absent")
def test_real_hybrid(monkeypatch):
    monkeypatch.setenv("RAG_GENERATOR_PROVIDER", "hybrid")
    model = build_generator()
    result = model.generate("What is the capital of France and how should we create daily backups?",
                            [FIRST, hit("city", "The capital of France is Paris.")], 100)
    assert result.text == f"[1] Paris\n[2] {FIRST.chunk.text}"


def test_multi_source_content_and_missing_evidence():
    import json
    from pathlib import Path
    from app.ingestion import chunk_document
    from app.models import DocumentIn
    from app.reranking import LexicalReranker

    root = Path(__file__).resolve().parents[1] / "evals"
    docs = json.loads((root / "corpus.json").read_bytes())["documents"]
    questions = json.loads((root / "dataset.json").read_bytes())["cases"]
    expected = {
        "citations-and-access": ["document identifier", "source location", "Recheck permissions"],
        "provider-and-traces": ["exponential backoff", "correlate the trace"],
    }
    for case in questions:
        if case["id"] not in expected:
            continue
        for missing in (None, *case["relevant_document_ids"]):
            retriever = InMemoryHybridRetriever()
            for doc in docs:
                if doc["id"] != missing:
                    retriever.add(chunk_document(DocumentIn(**doc)))
            question = case["question"]
            hits = LexicalReranker().rank(question, retriever.search(question, 5))
            output = HybridGenerator(QA()).generate(question, hits, 700)
            if missing:
                assert output.text == ABSTENTION and not output.used
            else:
                assert all(phrase in output.text for phrase in expected[case["id"]])
