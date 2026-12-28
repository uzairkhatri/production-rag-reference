from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import service
from app.generation import ExtractiveGenerator
from app.ingestion import Chunk
from app.main import app
from app.openai_adapter import OpenAIGenerator
from app.retrieval import Hit, InMemoryHybridRetriever
from app.semantic import SemanticGenerator


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(service, "retriever", InMemoryHybridRetriever())
    monkeypatch.setattr(service, "generator", ExtractiveGenerator())
    with TestClient(app) as api:
        yield api


def doc(text, key="one"):
    return dict(id=key, text=text, source="local", title="Guide")


def test_shorter_document_removes_previous_tail(client):
    assert client.post("/documents", json=doc("obsolete " * 300)).json()["chunks"] == 3
    client.post("/documents", json=doc("unchanged", "two")).raise_for_status()
    client.post("/documents", json=doc("replacement")).raise_for_status()
    row = client.post("/query", json={"question": "obsolete"}).json()
    assert row["retrieved"] == 2 and not row["citations"]
    assert client.post("/query", json={"question": "unchanged"}).json()["answer"] == "unchanged"


@pytest.mark.parametrize("field", ["text", "title", "source", "id"])
def test_blank_update_rejected(client, field):
    client.post("/documents", json=doc("valid")).raise_for_status()
    assert client.post("/documents", json={**doc("new"), field: "  "}).status_code == 422
    assert client.post("/query", json={"question": "valid"}).json()["answer"] == "valid"


def test_bounded_preview(client, monkeypatch):
    monkeypatch.setattr(service, "settings", SimpleNamespace(
        max_context_words=2, token_budget=100, chunk_words=120, chunk_overlap=20))
    client.post("/documents", json=doc("visible evidence omitted")).raise_for_status()
    row = client.post("/query", json={"question": "visible"}).json()
    assert row["citations"][0]["excerpt"] == row["answer"] == "visible evidence"


def test_provider_preview_is_bounded():
    fake = SimpleNamespace(responses=SimpleNamespace(create=lambda **kw: SimpleNamespace(output_text="ok")))
    generator = OpenAIGenerator(client=fake)
    hit = Hit(Chunk("c", "d", "Title", "source", "one two three"), 1)
    assert generator.generate("test", [hit], 2).used[0].evidence == "one two"


def test_late_answer_visible_in_citation(client, monkeypatch):
    generator = SemanticGenerator.__new__(SemanticGenerator)
    generator.tokenizer = SimpleNamespace(encode=lambda _: SimpleNamespace(ids=[0]))
    generator.score = lambda *_: (1, "Paris")
    monkeypatch.setattr(service, "generator", generator)
    client.post("/documents", json=doc("introduction " * 30 + "Paris")).raise_for_status()
    row = client.post("/query", json={"question": "Paris"}).json()
    assert row["citations"][0]["excerpt"] == row["answer"] == "Paris"
