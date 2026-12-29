import csv
from pathlib import Path

from app.bm25 import BM25, supported_candidates
from app.factory import build_search
from app.ingestion import Chunk
from scripts.paragraph_summary import summarize


def chunk(key, text):
    return Chunk(key, key, "", "", text)


def test_optional_bm25(monkeypatch):
    monkeypatch.setenv("RAG_SEARCH", "bm25")
    search, ranker = build_search()
    assert search.search("rare", 5) == []
    search.add([chunk("a", "common common common"), chunk("b", "common rare"),
                chunk("c", "common common common")])
    hits = search.search("common rare", 3)
    assert [h.chunk.id for h in ranker.rank("common rare", hits)] == ["b", "a", "c"]
    search.add([chunk("b", "common")])
    assert not search.search("rare", 5)
    assert len(search.search("common", 5)) == 3


def test_coverage_filter():
    hits = BM25([chunk("a", "red yellow blue"), chunk("b", "yellow")]).search("yellow", 5)
    assert [h.chunk.id for h in supported_candidates("yellow red blue green", hits)] == ["a"]
    assert not supported_candidates("the", hits)


def test_paired_report():
    with (Path(__file__).resolve().parents[1] / "evals/paragraphs.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 300
    assert len({(r["paragraph"], r["negative"]) for r in rows}) == 300
    assert len({r["paragraph"] for r in rows}) == 150
    assert summarize(rows, "local") == dict(first=125, top5=141, answered=142, span=123, refused=8)
    assert summarize(rows, "bm25") == dict(first=136, top5=145, answered=142, span=134, refused=8)
    assert summarize(rows, "filtered") == dict(first=73, top5=73, answered=74, span=72, refused=89)
