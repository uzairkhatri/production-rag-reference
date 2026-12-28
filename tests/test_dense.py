import os

import pytest
from fastapi.testclient import TestClient

from app import service
from app.dense import DenseSearch, PreserveOrder, fuse
from app.factory import build_search
from app.generation import ExtractiveGenerator
from app.ingestion import Chunk
from app.main import app
from app.retrieval import Hit
from scripts.search_eval import calibrate


class Vector:
    def __init__(self, value):
        self.value = value

    def __matmul__(self, other):
        return 1.0 if self.value == other.value else 0.1


class FakeEncoder:
    def embed(self, texts):
        return [Vector("animals" if "cat" in t or "kitten" in t else "other") for t in texts]


class FakeRanker:
    def score(self, query, texts):
        return [-1.0 if "dog" in t else -3.0 for t in texts]


def chunk(key, text, doc=None):
    return Chunk(key, doc or key, "", "local", text)


def test_semantic_candidate_and_deterministic_ties():
    model = DenseSearch(FakeEncoder())
    assert model.search("cat", 3) == []
    model.add([chunk("b", "dog"), chunk("a", "dog"), chunk("z", "kitten")])
    assert [h.chunk.id for h in model.search("cat", 4)] == ["z", "a", "b"]
    assert model.search("   ", 3) == []
    assert model.search("cat", 0) == []


def test_fusion_drops_zero_matches_and_rewards_agreement():
    one, two = chunk("a", "one"), chunk("b", "two")
    result = fuse([Hit(one, 1), Hit(two, .9)], [Hit(two, 4), Hit(one, 0)])
    assert [h.chunk.id for h in result] == ["b", "a"]
    assert fuse([], [Hit(one, 0)]) == []


def test_atomic_replacement_removes_trailing_chunks_and_keeps_other_documents():
    model = DenseSearch(FakeEncoder())
    model.add([chunk("a0", "cat", "a"), chunk("a1", "kitten", "a"), chunk("b", "dog")])
    model.add([chunk("a0", "updated", "a")])
    assert {h.chunk.text for h in model.search("cat", 10)} == {"updated", "dog"}


def test_failed_embedding_leaves_existing_index_intact(monkeypatch):
    model = DenseSearch(FakeEncoder())
    model.add([chunk("a", "original")])
    with monkeypatch.context() as m:
        m.setattr(model.encoder, "embed", lambda _: [])
        with pytest.raises(ValueError):
            model.add([chunk("a", "new")])
    assert model.search("cat", 1)[0].chunk.text == "original"


def test_rerank_before_cutoff_and_threshold_on_raw_logits():
    model = DenseSearch(FakeEncoder(), FakeRanker(), threshold=-1)
    model.add([chunk("a", "cat"), chunk("b", "dog")])
    top, = model.search("cat", 1)
    assert top.chunk.id == "b" and 0 < top.score < 1
    model.threshold = -0.9
    assert not model.search("cat", 1)


def test_invalid_scores_rejected():
    with pytest.raises(ValueError):
        DenseSearch(FakeEncoder(), threshold=0.1)
    with pytest.raises(ValueError):
        DenseSearch(FakeEncoder(), FakeRanker(), float("nan"))


def test_calibration_ignores_holdout_and_negatives():
    rows = [dict(split="calibration", required=["a"], logit=2),
            dict(split="calibration", required=["b"], logit=1),
            dict(split="calibration", required=[], logit=-3),
            dict(split="test", required=["a"], logit=-5)]
    assert calibrate(rows) == 1
    with pytest.raises(ValueError):
        calibrate(rows[2:])


def test_rejected_search_reaches_api_without_citations(monkeypatch):
    model = DenseSearch(FakeEncoder(), FakeRanker(), 0)
    model.add([chunk("a", "cat")])
    monkeypatch.setattr(service, "retriever", model)
    monkeypatch.setattr(service, "reranker", PreserveOrder())
    monkeypatch.setattr(service, "generator", ExtractiveGenerator())
    with TestClient(app) as client:
        row = client.post("/query", json={"question": "cat"}).json()
    assert row["citations"] == [] and row["retrieved"] == 0


def test_missing_models_fail_at_startup(monkeypatch):
    monkeypatch.setenv("RAG_SEARCH", "rerank")
    monkeypatch.delenv("RAG_RANK_DIR", raising=False)
    with pytest.raises(RuntimeError, match="RAG_RANK_DIR"):
        build_search()


@pytest.mark.skipif(not (os.getenv("RAG_EMBED_DIR") and os.getenv("RAG_RANK_DIR")),
                    reason="optional retrieval files absent")
def test_real_retrieval(monkeypatch):
    monkeypatch.setenv("RAG_SEARCH", "rerank")
    monkeypatch.delenv("RAG_MIN_LOGIT", raising=False)
    search, order = build_search()
    search.add([chunk("a", "The capital of France is Paris."),
                chunk("b", "The backup schedule runs hourly.")])
    question = "Where is Paris?"
    assert order.rank(question, search.search(question, 1))[0].chunk.id == "a"


def test_embedding_search_uses_no_keyword_fusion():
    from app.dense import EmbeddingSearch
    index = EmbeddingSearch(FakeEncoder())
    index.add([chunk("a", "dog"), chunk("b", "kitten")])
    assert index.search("cat", 1)[0].chunk.id == "b"
    assert not index.search("cat", -1)


@pytest.mark.skipif(not os.getenv("RAG_EMBED_DIR"), reason="optional embeddings absent")
@pytest.mark.parametrize("mode", ["dense", "fusion"])
def test_live_search_api(mode, monkeypatch):
    monkeypatch.setenv("RAG_SEARCH", mode)
    monkeypatch.delenv("RAG_MIN_LOGIT", raising=False)
    search, order = build_search()
    monkeypatch.setattr(service, "retriever", search)
    monkeypatch.setattr(service, "reranker", order)
    monkeypatch.setattr(service, "generator", ExtractiveGenerator())
    with TestClient(app) as client:
        for key, body in [("animal", "A kitten is a young cat."), ("other", "A tennis match.")]:
            assert client.post("/documents", json=dict(id=key, title=key, text=body,
                                                       source="test")).status_code == 201
        result = client.post("/query", json={"question": "What is a kitten?", "top_k": 1}).json()
        assert result["citations"][0]["document_id"] == "animal"
