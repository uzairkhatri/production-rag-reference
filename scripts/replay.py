"""Build a portable, offline replay from both checked-in benchmark suites."""
import json
from pathlib import Path

from app.benchmark import Corpus, Dataset, evaluate_benchmark

ROOT = Path(__file__).resolve().parents[1]


def cases():
    for prefix in ("evidence-", ""):
        def read(name):
            return (ROOT / "evals" / f"{prefix}{name}.json").read_text(encoding="utf-8")

        corpus = Corpus.model_validate_json(read("corpus"))
        dataset = Dataset.model_validate_json(read("dataset"))
        documents = {doc.id: doc.text for doc in corpus.documents}
        for row in evaluate_benchmark(corpus, dataset)["cases"]:
            row["source"] = documents[row["retrieved_document_ids"][0]]
            yield row


def render():
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    return template.replace("__ROWS__", json.dumps(list(cases())).replace("<", r"\u003c"))


if __name__ == "__main__":
    output = ROOT / "reports/replay.html"
    output.parent.mkdir(exist_ok=True)
    output.write_text(render(), encoding="utf-8")
    print(output)
