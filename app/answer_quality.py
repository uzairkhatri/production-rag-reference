"""Deterministic requirements for labelled answers. No labels enter generation."""
import re


def normalize(text):
    text = text.casefold().replace("%", " percent ").replace("$", " usd ")
    return " ".join(re.findall(r"\d+(?:\.\d+)*|[^\W\d_]+", text))


def contains(text, alternatives):
    text = " " + normalize(text) + " "
    return any(" " + normalize(value) + " " in text for value in alternatives)


def answer_failures(generated, requirements, hits):
    failures = []
    for source, groups in requirements.items():
        evidence = [used.evidence for used in generated.used
                    if used.chunk.document_id == source
                    and any(used.chunk == hit.chunk and hit.score > 0 for hit in hits)
                    and used.evidence in used.chunk.text]
        for group in groups:
            if not contains(generated.text, group):
                failures.append("answer_content:" + source + ":" + group[0])
            if not any(contains(passage, group) for passage in evidence):
                failures.append("answer_source:" + source + ":" + group[0])
    return failures
