"""Paired diagnostic on SQuAD v2 paragraphs, without retrieval or paid calls."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import string
from time import perf_counter

from app.config import settings
from app.generation import ExtractiveGenerator
from app.ingestion import Chunk
from app.retrieval import Hit
from app.semantic import SemanticGenerator


def sample(data, previous, count):
    excluded = {x["id"] for x in previous["data"]}
    contexts = {" ".join(x["context"].split()) for x in previous["data"]}
    groups = {True: [], False: []}
    seen = set()
    for topic in data["data"]:
        for paragraph in topic["paragraphs"]:
            context = " ".join(paragraph["context"].split())
            if context in contexts or any(q["id"] in excluded for q in paragraph["qas"]):
                continue
            for q in paragraph["qas"]:
                answers = [a["text"] for a in q["answers"]]
                if q["id"] in seen or bool(answers) == q["is_impossible"]:
                    raise ValueError("Duplicate ID or inconsistent labels")
                seen.add(q["id"])
                groups[bool(answers)].append((q["id"], q["question"], context, answers))
    if count < 1 or count > min(map(len, groups.values())):
        raise ValueError("Invalid sample size per class")
    rng = random.Random(42)
    rows = rng.sample(groups[True], count) + rng.sample(groups[False], count)
    rng.shuffle(rows)
    return rows


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def scores(text, answers):
    tokens = normalize(text)
    exact = f1 = 0.0
    for answer in answers:
        gold = normalize(answer)
        common = sum((Counter(tokens) & Counter(gold)).values())
        if tokens == gold:
            return 1.0, 1.0
        if common:
            f1 = max(f1, 2 * common / (len(tokens) + len(gold)))
    return exact, f1


def evaluate(generator, rows):
    cases = []
    for key, question, context, answers in rows:
        hit = Hit(Chunk(key, key, "", "", context), 1.0)
        start = perf_counter()
        result = generator.generate(question, [hit], settings.max_context_words)
        elapsed = (perf_counter() - start) * 1000
        answered = bool(result.used)
        em, f1 = scores(result.text, answers) if answered and answers else (0, 0)
        cases.append(dict(id=key, supported=bool(answers), answered=answered,
                          exact=em, f1=f1, reason=result.evidence_reason, ms=elapsed))
    positive = [r for r in cases if r["supported"]]
    negative = [r for r in cases if not r["supported"]]
    times = sorted(r["ms"] for r in cases)
    return dict(supported=len(positive), retained=sum(r["answered"] for r in positive),
                unsupported=len(negative), declined=sum(not r["answered"] for r in negative),
                exact=sum(r["exact"] for r in positive), f1=sum(r["f1"] for r in positive)/len(positive),
                p50_ms=times[math.ceil(len(times)*.5)-1], p95_ms=times[math.ceil(len(times)*.95)-1],
                cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dev", "previous", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--per-class", type=int, default=500)
    args = parser.parse_args()
    rows = sample(json.loads(args.dev.read_text(encoding="utf-8")),
                  json.loads(args.previous.read_text(encoding="utf-8")), args.per_class)
    print(json.dumps({"local": evaluate(ExtractiveGenerator(), rows),
                      "semantic": evaluate(SemanticGenerator(args.model), rows)}, indent=2))
