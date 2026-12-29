"""Measure hybrid generator decisions after each search backend on runbook fixtures."""
import argparse
import json
from pathlib import Path

from app.config import settings
from app.dense import DenseSearch, EmbeddingSearch, Encoder
from app.hybrid import HybridGenerator
from app.reranking import LexicalReranker
from app.retrieval import InMemoryHybridRetriever
from app.semantic import SemanticGenerator
from scripts.search_eval import runbooks


def compare(encoder, ranker, generator):
    results = {}
    for name in ("local", "dense", "fusion", "rerank"):
        rows = []
        for prefix in ("", "evidence-"):
            chunks, cases = runbooks(prefix)
            index = {"local": InMemoryHybridRetriever(), "dense": EmbeddingSearch(encoder),
                     "fusion": DenseSearch(encoder), "rerank": DenseSearch(encoder, ranker)}[name]
            index.add(chunks)
            for key, question, required, _ in cases:
                hits = index.search(question, 5)
                if name == "local":
                    hits = LexicalReranker().rank(question, hits)
                answer = generator.generate(question, hits, settings.max_context_words)
                rows.append(dict(id=key, required=required, reason=answer.evidence_reason,
                                 sources=[h.chunk.document_id for h in answer.used]))
        results[name] = dict(
            exact=sum(bool(r["required"]) and set(r["required"]) == set(r["sources"]) for r in rows),
            retained=sum(bool(r["required"]) and bool(r["sources"]) for r in rows),
            declined=sum(not r["required"] and not r["sources"] for r in rows), cases=rows)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("embed", "rank", "qa"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(Encoder(args.embed, 256), Encoder(args.rank, 384),
                             HybridGenerator(SemanticGenerator(args.qa))), indent=2))
