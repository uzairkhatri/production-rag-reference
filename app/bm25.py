"""Optional static index for comparing lexical search on paragraph collections."""
from collections import Counter
from math import log

from .retrieval import Hit, tokens


class BM25:
    def __init__(self, chunks):
        self.rows = [(c, Counter(tokens(c.text))) for c in chunks]
        n = len(self.rows)
        self.average = sum(sum(tf.values()) for _, tf in self.rows) / max(n, 1) or 1
        df = Counter(term for _, tf in self.rows for term in tf)
        self.idf = {t: log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, question, top_k):
        terms = sorted(set(tokens(question)) & self.idf.keys())
        hits = []
        for chunk, tf in self.rows:
            norm = 1.2 * (0.25 + 0.75 * sum(tf.values()) / self.average)
            score = sum(self.idf[t] * tf[t] * 2.2 / (tf[t] + norm) for t in terms)
            if score:
                hits.append(Hit(chunk, score))
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:top_k]


def supported_candidates(question, hits):
    """Optional conservative filter. Lexical coverage cannot establish entailment."""
    from .hybrid import terms
    focus = terms(question)
    return [h for h in hits if focus and
            4 * len(focus & terms(h.chunk.text)) >= 3 * len(focus)]


class BM25Search:
    """Rebuild a small in-memory index on write, keeping reads on a complete snapshot."""
    def __init__(self):
        from threading import RLock
        self.lock = RLock()
        self.index = BM25([])

    def add(self, chunks):
        chunks = list(chunks)
        changed = {chunk.document_id for chunk in chunks}
        with self.lock:
            kept = [c for c, _ in self.index.rows if c.document_id not in changed]
            self.index = BM25(kept + chunks)

    def search(self, question, top_k):
        with self.lock:
            snapshot = self.index
        return snapshot.search(question, top_k)
