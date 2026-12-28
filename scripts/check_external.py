"""Measure refusal behavior on a supplied flat SQuAD fixture, with gold context."""
import argparse
import json
import re
from pathlib import Path

from app.config import settings
from app.evidence import _terms
from app.generation import ExtractiveGenerator
from app.ingestion import Chunk
from app.retrieval import Hit


def subject_match(question, context):
    """Experimental sentence overlap filter. No labels enter the decision."""
    terms = _terms(question) - {"who", "where", "when", "why"}
    if not terms:
        return False
    visible = " ".join(context.split()[:settings.max_context_words])
    return any(2 * len(terms & _terms(sentence)) >= len(terms)
               for sentence in re.split(r"(?<=[.!?])\s+", visible))


def measure(data, overlap=False):
    rows = []
    seen = set()
    for example in data["data"]:
        key = example["id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Expected unique nonempty question IDs")
        seen.add(key)
        question, context = example["question"], example["context"]
        answers = example["answers"]["text"]
        if not isinstance(answers, list) or not all(isinstance(a, str) and a.strip() for a in answers):
            raise ValueError("Expected a list of nonempty reference answers")
        if not question.strip() or not context.strip():
            raise ValueError("Missing question or context")
        hit = Hit(Chunk(key, key, "", "", context), 1.0)
        result = ExtractiveGenerator().generate(question, [hit], settings.max_context_words)
        blocked = overlap and bool(result.used) and not subject_match(question, context)
        rows.append(dict(id=key, supported=bool(answers), declined=blocked or not result.used,
                         reason="weak_subject_match" if blocked else result.evidence_reason))
    positive = [r for r in rows if r["supported"]]
    negative = [r for r in rows if not r["supported"]]
    if not positive or not negative:
        raise ValueError("Both supported and unsupported examples are required")
    return dict(supported=len(positive), retained=sum(not r["declined"] for r in positive),
                unsupported=len(negative), rejected=sum(r["declined"] for r in negative),
                cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--overlap", action="store_true", help="Test 50 percent sentence overlap")
    args = parser.parse_args()
    print(json.dumps(measure(json.loads(args.fixture.read_text(encoding="utf-8")), args.overlap), indent=2))
