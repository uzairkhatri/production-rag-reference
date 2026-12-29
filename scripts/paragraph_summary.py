"""Summarize paired outcomes without re-downloading any data."""
import csv
from pathlib import Path


def summarize(rows, mode):
    positive = [r for r in rows if r["negative"] == "0"]
    negative = [r for r in rows if r["negative"] == "1"]
    ranks = [int(r[mode + "_rank"]) for r in positive]
    return dict(first=ranks.count(1), top5=sum(rank > 0 for rank in ranks),
                answered=sum(int(r[mode + "_answered"]) for r in positive),
                span=sum(int(r[mode + "_span"]) for r in positive),
                refused=sum(r[mode + "_answered"] == "0" for r in negative))


if __name__ == "__main__":
    with (Path(__file__).resolve().parents[1] / "evals/paragraphs.csv").open() as f:
        rows = list(csv.DictReader(f))
    for mode in ("local", "bm25", "filtered"):
        print(mode, summarize(rows, mode))
