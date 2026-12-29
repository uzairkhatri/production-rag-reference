"""Select a QA margin on calibration examples before scoring fresh test questions."""
import csv
import hashlib
import random
import sys
from pathlib import Path

from app.bm25 import BM25
from app.generation import ExtractiveGenerator
from app.ingestion import Chunk
from app.semantic import SemanticGenerator
from scripts.paragraph_eval import ROOT, read
from scripts.semantic_eval import scores


def cases(folder):
    dev = read(folder / "dev.json", "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8")
    old = read(folder / "sample.json", "17cdda9be5d18972d2834776734355ff7af3723086fd13c065183a05dbed46ba")
    used = {q["id"] for q in old}
    for name in ("semantic-decisions", "hybrid-decisions", "search-decisions", "paragraphs"):
        with (ROOT / f"{name}.csv").open() as f:
            used.update(r.get("question_id") or r["id"] for r in csv.DictReader(f))
    pool = {}
    for article in dev:
        for p in article["paragraphs"]:
            body = " ".join(p["context"].split())
            qs = [q for q in p["qas"] if q["id"] not in used]
            if len(body.split()) <= 240 and len({q["is_impossible"] for q in qs}) == 2:
                pool[body] = qs
    rng = random.Random(4187)
    chunks, rows = [], []
    for i, (body, questions) in enumerate(rng.sample(list(pool.items()), 150)):
        key = f"p{i}"
        chunks.append(Chunk(key, key, "", "", body))
        for negative in (False, True):
            q = rng.choice([q for q in questions if q["is_impossible"] == negative])
            rows.append((key, q))
    return BM25(chunks), rows


def choose(rows):
    if not rows or any(r["split"] != "calibration" for r in rows):
        raise ValueError("Expected calibration rows only")
    correct = sum(r["exact"] for r in rows)
    if not correct:
        raise ValueError("No correct calibration answers")
    options = []
    for threshold in range(21):
        kept = sum(r["exact"] for r in rows if r["margin"] > threshold)
        refused = sum(r["negative"] for r in rows if r["margin"] <= threshold)
        if kept * 10 >= correct * 9:
            options.append((kept + refused, kept, -threshold))
    return -max(options)[2]


class ObservedQA(SemanticGenerator):
    def score(self, question, context):
        margin, answer = super().score(question, context)
        self.peak = max(self.peak, margin)
        return margin, answer


def evaluate(index, model, rows, split, threshold):
    for key, q in rows:
        question = q["question"]
        hits = index.search(question, 5)
        local = ExtractiveGenerator().generate(question, hits, 240)
        model.peak = 0
        model.min_margin = 0
        raw = model.generate(question, hits, 240)
        margin = model.peak if raw.used else 0
        exact = bool(raw.used and raw.used[0].chunk.id == key and
                     scores(raw.text, [a["text"] for a in q["answers"]])[0])
        if split == "test":
            model.min_margin = threshold
            guarded = model.generate(question, hits, 240)
            if bool(guarded.used) != (margin > threshold) or (guarded.used and guarded != raw):
                raise RuntimeError("Gate mismatch")
        yield dict(id=q["id"], paragraph=key, split=split, negative=int(q["is_impossible"]),
                   local=int(bool(local.used)), margin=margin, exact=int(exact))


def main(folder):
    for name, digest in [
        ("model_quantized.onnx", "4db70e7a019e32bf652fb9d30a5c24d18b6949fae2f1dd00d9fe6d43052b77cd"),
        ("tokenizer.json", "7b62d797c95d1563d3467f48daad0eca3e150f2d587e7e687b557c9ef1b25473"),
    ]:
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    index, rows = cases(folder)
    model = ObservedQA(folder)
    calibration = list(evaluate(index, model, rows[:100], "calibration", 0))
    threshold = choose(calibration)
    print("Selected margin", threshold, file=sys.stderr)
    test = list(evaluate(index, model, rows[100:], "test", threshold))
    writer = csv.DictWriter(sys.stdout, fieldnames=[*test[0], "threshold", "accepted"], lineterminator="\n")
    writer.writeheader()
    for row in calibration + test:
        writer.writerow(dict(row, threshold=threshold, accepted=int(row["margin"] > threshold)))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
