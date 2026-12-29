import math
import re
from collections import Counter
from dataclasses import dataclass, field
from threading import RLock
from .ingestion import Chunk

WORD = re.compile(r"[a-zA-Z0-9_]+")

def tokens(text: str) -> list[str]:
    return [x.lower() for x in WORD.findall(text)]

def search_terms(text: str):
    # Give inflected matches partial credit without changing the generator tokenizer.
    for term in tokens(text):
        yield term
        if len(term) >= 4 and term.endswith("s") and not term.endswith(("ss", "us", "is")):
            yield term[:-1]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    # Generation can narrow the evidence without changing retrieval identity.
    evidence_text: str | None = field(default=None, compare=False)

    @property
    def evidence(self) -> str:
        return self.chunk.text if self.evidence_text is None else self.evidence_text

class InMemoryHybridRetriever:
    """Local deterministic retriever.

    v0.1 combines lexical overlap and cosine similarity over token-frequency
    vectors. The interface is deliberately replaceable by a production
    vector/keyword backend without changing the API layer.
    """
    def __init__(self) -> None:
        self._chunks: tuple[Chunk, ...] = ()
        self._lock = RLock()

    def add(self, chunks: list[Chunk]) -> None:
        """Replace all chunks for each supplied document in a single snapshot."""
        replaced = {c.document_id for c in chunks}
        with self._lock:
            retained = tuple(c for c in self._chunks if c.document_id not in replaced)
            self._chunks = retained + tuple(chunks)

    @staticmethod
    def _cosine(a: Counter, b: Counter) -> float:
        dot = sum(v * b[k] for k, v in a.items())
        na = math.sqrt(sum(v*v for v in a.values()))
        nb = math.sqrt(sum(v*v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, top_k: int) -> list[Hit]:
        q = Counter(tokens(query))
        qset = set(q)
        hits = []
        with self._lock:
            snapshot = self._chunks
        for chunk in snapshot:
            ct = Counter(search_terms(chunk.text))
            lexical = len(qset.intersection(ct)) / max(1, len(qset))
            semantic_proxy = self._cosine(q, ct)
            hits.append(Hit(chunk, 0.6 * lexical + 0.4 * semantic_proxy))
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:top_k]
