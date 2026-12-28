"""Check the optional model against both repository suites with retrieval."""
import argparse
import json
from pathlib import Path

from app.benchmark import Corpus, Dataset
from app.config import settings
from app.ingestion import chunk_document
from app.reranking import LexicalReranker
from app.retrieval import InMemoryHybridRetriever
from app.semantic import SemanticGenerator


def check(generator, prefix):
    root = Path(__file__).resolve().parents[1] / "evals"
    corpus = Corpus.model_validate_json((root / f"{prefix}corpus.json").read_bytes())
    dataset = Dataset.model_validate_json((root / f"{prefix}dataset.json").read_bytes())
    retriever = InMemoryHybridRetriever()
    for doc in corpus.documents:
        retriever.add(chunk_document(doc, settings.chunk_words, settings.chunk_overlap))
    rows = []
    for case in dataset.cases:
        hits = LexicalReranker().rank(case.question, retriever.search(case.question, 5))
        output = generator.generate(case.question, hits, settings.max_context_words)
        rows.append(dict(id=case.id, required=case.relevant_document_ids, supported=bool(case.relevant_document_ids),
                         answered=bool(output.used), text=output.text,
                         sources=[h.chunk.document_id for h in output.used]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    model = SemanticGenerator(parser.parse_args().model)
    rows = check(model, "") + check(model, "evidence-")
    print(json.dumps(dict(retained=sum(r["supported"] and r["answered"] for r in rows),
                          declined=sum(not r["supported"] and not r["answered"] for r in rows),
                          cases=rows), indent=2))
