"""Compare retrieval rankings and a conservative optional top-logit gate."""
import argparse
import csv
import json
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter

from app.benchmark import Corpus, Dataset
from app.dense import DenseSearch, Encoder, EmbeddingSearch
from app.eval_runner import score_case
from app.ingestion import Chunk, chunk_document
from app.reranking import LexicalReranker
from app.retrieval import InMemoryHybridRetriever

ROOT = Path(__file__).resolve().parents[1] / "evals"


def fresh(dev, previous):
    used = {r["id"] for r in previous["data"]}
    for name in ("semantic", "hybrid"):
        with (ROOT / f"{name}-decisions.csv").open(encoding="utf-8") as f:
            used.update(r["question_id"] for r in csv.DictReader(f))
    paragraphs = [p for t in dev["data"] for p in t["paragraphs"]]
    seen = {" ".join(p["context"].split()) for p in paragraphs
            if any(q["id"] in used for q in p["qas"])}
    pool = []
    for p in paragraphs:
        body = " ".join(p["context"].split())
        if body in seen or len(body.split()) > 240:
            continue
        if len({q["is_impossible"] for q in p["qas"]}) == 2:
            pool.append((body, p["qas"]))
            seen.add(body)
    rng = random.Random(314)
    chunks, cases = [], []
    for i, (body, questions) in enumerate(rng.sample(pool, 60)):
        key = f"p{i}"
        chunks.append(Chunk(key, key, "", "", body))
        for negative in (False, True):
            q = rng.choice([q for q in questions if q["is_impossible"] == negative])
            cases.append((q["id"], q["question"], [] if negative else [key],
                          "calibration" if i < 20 else "test"))
    return chunks, cases


def runbooks(prefix):
    docs = Corpus.model_validate_json((ROOT / f"{prefix}corpus.json").read_bytes()).documents
    cases = Dataset.model_validate_json((ROOT / f"{prefix}dataset.json").read_bytes()).cases
    return ([chunk for d in docs for chunk in chunk_document(d)],
            [(c.id, c.question, c.relevant_document_ids, "runbooks") for c in cases])


def run(encoder, ranker, chunks, cases):
    local, model = InMemoryHybridRetriever(), DenseSearch(encoder, ranker)
    standalone = EmbeddingSearch(encoder)
    standalone.add(chunks)
    local.add(chunks)
    model.add(chunks)
    for key, question, required, split in cases:
        start = perf_counter()
        baseline = LexicalReranker().rank(question, local.search(question, 5))
        t1 = perf_counter()
        dense = standalone.search(question, 5)
        td = perf_counter()
        _, fused = model.candidates(question)
        t2 = perf_counter()
        reranked, logit = model.rerank(question, fused, 5)
        t3 = perf_counter()
        row = dict(id=key, split=split, required=required, logit=logit,
                   local_ms=(t1-start)*1000, dense_ms=(td-t1)*1000, fusion_ms=(t2-td)*1000, rerank_ms=(t3-td)*1000)
        for name, hits in [("local", baseline), ("dense", dense), ("fusion", fused), ("rerank", reranked)]:
            row[name] = dict(ids=[h.chunk.document_id for h in hits[:5]],
                             scores=score_case(hits[:5], tuple(required)))
        yield row


def calibrate(rows):
    # Highest threshold retaining all calibration positives. Never read test labels here.
    positives = [r["logit"] for r in rows if r["split"] == "calibration" and r["required"]]
    if not positives or None in positives:
        raise ValueError("Calibration positives must have candidates")
    return min(positives)


def summary(rows, threshold):
    positive = [r for r in rows if r["required"]]
    negative = [r for r in rows if not r["required"]]
    report = {}
    for name in ("local", "dense", "fusion", "rerank"):
        report[name] = dict(recall=mean(r[name]["scores"][0] for r in positive),
                            mrr=mean(r[name]["scores"][1] for r in positive),
                            first=sum(r[name]["scores"][1] == 1 for r in positive))
    def blocked(r):
        return r["logit"] is None or r["logit"] < threshold
    report["gate"] = dict(positive=len(positive), negative=len(negative),
                          positive_blocked=sum(map(blocked, positive)),
                          negative_blocked=sum(map(blocked, negative)))
    report["median_ms"] = {k: median(r[k] for r in rows)
                           for k in ("local_ms", "dense_ms", "fusion_ms", "rerank_ms")}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("embed", "rank", "dev", "previous"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    models = Encoder(args.embed, 256), Encoder(args.rank, 384)
    items = fresh(json.loads(args.dev.read_bytes()), json.loads(args.previous.read_bytes()))
    rows = list(run(*models, *items))
    threshold = calibrate(rows)
    for prefix in ("", "evidence-"):
        rows.extend(run(*models, *runbooks(prefix)))
    reports = {s: summary([r for r in rows if r["split"] == s], threshold)
               for s in ("calibration", "test", "runbooks")}
    print(json.dumps(dict(threshold=threshold, reports=reports, cases=rows), indent=2))
