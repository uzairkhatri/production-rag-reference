"""Compare three generators on previously unused paragraphs and engineering fixtures."""
import argparse
import csv
import json
from pathlib import Path

from app.generation import ExtractiveGenerator
from app.hybrid import HybridGenerator
from app.semantic import SemanticGenerator
from scripts.check_runbooks import check
from scripts.semantic_eval import evaluate, sample

ROOT = Path(__file__).resolve().parents[1]


def fresh_rows(dev, previous, used, size):
    prior = list(previous["data"])
    found = set()
    for topic in dev["data"]:
        for paragraph in topic["paragraphs"]:
            for q in paragraph["qas"]:
                if q["id"] in used:
                    found.add(q["id"])
                    prior.append(dict(id=q["id"], context=paragraph["context"]))
    if found != used:
        raise ValueError("Earlier evaluation IDs missing from development split")
    return sample(dev, {"data": prior}, size)


def engineering(generator):
    rows = check(generator, "") + check(generator, "evidence-")
    supported = [r for r in rows if r["supported"]]
    multi = [r for r in supported if len(r["required"]) > 1]
    return dict(retained=sum(r["answered"] for r in supported),
                declined=sum(not r["answered"] and not r["supported"] for r in rows),
                exact_sources=sum(set(r["required"]) == set(r["sources"]) for r in supported),
                multi_exact=sum(set(r["required"]) == set(r["sources"]) for r in multi),
                cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "previous", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--per-class", type=int, default=500)
    args = parser.parse_args()
    with (ROOT / "evals/semantic-decisions.csv").open(encoding="utf-8") as f:
        used = {row["question_id"] for row in csv.DictReader(f)}
    if len(used) != 1000:
        raise ValueError("Expected 1,000 previous question IDs")
    rows = fresh_rows(json.loads(args.dev.read_bytes()), json.loads(args.previous.read_bytes()),
                      used, args.per_class)
    qa = SemanticGenerator(args.model)
    results = {"paragraphs": len({row[2] for row in rows})}
    for name, generator in (("local", ExtractiveGenerator()), ("semantic", qa),
                            ("hybrid", HybridGenerator(qa))):
        results[name] = dict(external=evaluate(generator, rows), engineering=engineering(generator))
    print(json.dumps(results, indent=2))
