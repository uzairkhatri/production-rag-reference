"""Reproduce a paired external diagnostic using the public SQuAD 2.0 training split."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

from app.bm25 import BM25, supported_candidates
from app.generation import ExtractiveGenerator
from app.ingestion import Chunk
from app.reranking import rerank
from app.retrieval import InMemoryHybridRetriever

ROOT = Path(__file__).resolve().parents[1] / "evals"


def read(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected input: {path}")
    return json.loads(raw)["data"]


def sample(folder):
    data = read(folder / "train.json", "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002")
    dev = read(folder / "v2.json", "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8")
    prior = read(folder / "sample.json", "17cdda9be5d18972d2834776734355ff7af3723086fd13c065183a05dbed46ba")
    used = {q["id"] for q in prior}
    for name in ("semantic", "hybrid", "search"):
        with (ROOT / f"{name}-decisions.csv").open() as f:
            used.update(r.get("question_id") or r["id"] for r in csv.DictReader(f))
    paragraphs = [(" ".join(p["context"].split()), p["qas"])
                  for article in data for p in article["paragraphs"]]
    seen = {body for body, qs in paragraphs if any(q["id"] in used for q in qs)}
    seen.update(" ".join(p["context"].split()) for t in dev for p in t["paragraphs"])
    pool = []
    for body, qs in paragraphs:
        if body in seen or len(body.split()) > 240:
            continue
        if len({q["is_impossible"] for q in qs}) == 2:
            pool.append((body, qs))
            seen.add(body)
    rng = random.Random(781)
    chunks, cases = [], []
    for i, (body, qs) in enumerate(rng.sample(pool, 150)):
        key = f"p{i}"
        chunks.append(Chunk(key, key, "", "", body))
        for negative in (False, True):
            q = rng.choice([q for q in qs if q["is_impossible"] == negative])
            cases.append((key, q))
    return chunks, cases


def measure(key, q, hits):
    output = ExtractiveGenerator().generate(q["question"], hits, 240)
    ids = [h.chunk.id for h in hits]
    span = any(" ".join(a["text"].split()) in h.evidence
               for h in output.used if h.chunk.id == key for a in q["answers"])
    return [" ".join(ids), ids.index(key) + 1 if key in ids and not q["is_impossible"] else 0,
            int(bool(output.used)), int(span)]


def main(folder):
    chunks, cases = sample(folder)
    local = InMemoryHybridRetriever()
    local.add(chunks)
    index = BM25(chunks)
    rows = []
    for key, q in cases:
        text = q["question"]
        old = measure(key, q, rerank(text, local.search(text, 5)))
        hits = index.search(text, 5)
        new = measure(key, q, hits)
        filtered = measure(key, q, supported_candidates(text, hits))
        rows.append([q["id"], key, int(q["is_impossible"]), *old, *new, *filtered])
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["id", "paragraph", "negative"] + [
        f"{mode}_{field}" for mode in ("local", "bm25", "filtered") for field in ("ids", "rank", "answered", "span")])
    writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
