"""Optional local dense retrieval, rank fusion and pairwise relevance scoring."""
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
from threading import RLock

from .ingestion import Chunk
from .retrieval import Hit, tokens


class Encoder:
    def __init__(self, directory, length):
        from tokenizers import Tokenizer
        import onnxruntime as ort
        ort.disable_telemetry_events()

        path = Path(directory)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=length)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.model = ort.InferenceSession(str(path / "model_quantized.onnx"), options,
                                          providers=["CPUExecutionProvider"])

    def run(self, items):
        import numpy as np

        encoded = self.tokenizer.encode_batch(items)
        feed = {name: np.asarray([getattr(row, attr) for row in encoded], dtype=np.int64)
                for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                   ("token_type_ids", "type_ids"))}
        return self.model.run(None, feed)[0], feed["attention_mask"]

    def embed(self, texts):
        import numpy as np

        output = []
        for start in range(0, len(texts), 8):
            states, mask = self.run(texts[start:start + 8])
            pooled = (states * mask[:, :, None]).sum(axis=1)
            output.extend(pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12))
        return output

    def score(self, query, texts):
        values = []
        for start in range(0, len(texts), 8):
            logits, _ = self.run([(query, text) for text in texts[start:start + 8]])
            values.extend(float(x) for x in logits[:, 0])
        return values


@dataclass(frozen=True)
class Entry:
    chunk: Chunk
    vector: object
    counts: Counter


def text(chunk):
    return (chunk.title + " " + chunk.text).strip()


def ranked(entries, values):
    return sorted((Hit(e.chunk, float(v)) for e, v in zip(entries, values, strict=True)),
                  key=lambda hit: (-hit.score, hit.chunk.id))


def bm25(entries, query):
    lengths = [entry.counts.total() for entry in entries]
    average = sum(lengths) / len(entries) or 1
    scores = [0.0] * len(entries)
    for word in sorted(set(tokens(query))):
        count = sum(word in e.counts for e in entries)
        if not count:
            continue
        weight = math.log(1 + (len(entries) - count + 0.5) / (count + 0.5))
        for i, entry in enumerate(entries):
            tf = entry.counts[word]
            scores[i] += weight * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths[i] / average))
    return ranked(entries, scores)


def fuse(dense, sparse):
    scores = Counter()
    chunks = {}
    for ranking in (dense, sparse):
        for position, hit in enumerate(ranking, start=1):
            if hit.score > 0:
                scores[hit.chunk.id] += 1 / (60 + position)
                chunks[hit.chunk.id] = hit.chunk
    return [Hit(chunks[key], scores[key]) for key in sorted(scores, key=lambda k: (-scores[k], k))]


class DenseSearch:
    def __init__(self, encoder, ranker=None, threshold=None):
        if threshold is not None and (ranker is None or not math.isfinite(threshold)):
            raise ValueError("A finite logit threshold requires a reranker")
        self.encoder, self.ranker, self.threshold = encoder, ranker, threshold
        self._entries = {}
        self._lock = RLock()

    def add(self, chunks):
        if not chunks:
            return
        texts = [text(c) for c in chunks]
        vectors = self.encoder.embed(texts)
        fresh = {c.id: Entry(c, v, Counter(tokens(t)))
                 for c, v, t in zip(chunks, vectors, texts, strict=True)}
        with self._lock:
            # An ingestion replaces every chunk of the submitted documents atomically.
            documents = {c.document_id for c in chunks}
            retained = {k: v for k, v in self._entries.items() if v.chunk.document_id not in documents}
            self._entries = {**retained, **fresh}

    def _dense(self, query):
        with self._lock:
            entries = list(self._entries.values())
        if not entries or not tokens(query):
            return [], []
        vector = self.encoder.embed([query])[0]
        dense = ranked(entries, (e.vector @ vector for e in entries))
        return dense, entries

    def candidates(self, query):
        dense, entries = self._dense(query)
        return dense, fuse(dense, bm25(entries, query)) if entries else []

    def rerank(self, query, fused, top_k):
        if not fused or top_k < 1:
            return [], None
        if self.ranker is None:
            return fused[:top_k], None
        candidates = fused[:max(10, top_k)]
        logits = self.ranker.score(query, [text(h.chunk) for h in candidates])
        if not all(math.isfinite(x) for x in logits):
            raise ValueError("Invalid relevance score")
        ordered = sorted(zip(candidates, logits, strict=True),
                         key=lambda row: (-row[1], row[0].chunk.id))
        # Downstream generators treat non-positive hit scores as unusable.
        hits = [Hit(h.chunk, 1 / (1 + math.exp(-max(-60, score)))) for h, score in ordered[:top_k]]
        return hits, ordered[0][1]

    def search(self, query, top_k):
        _, fused = self.candidates(query)
        hits, top = self.rerank(query, fused, top_k)
        if self.threshold is not None and (top is None or top < self.threshold):
            return []
        return hits


class EmbeddingSearch(DenseSearch):
    def search(self, query, top_k):
        dense, _ = self._dense(query)
        return [h for h in dense[:max(0, top_k)] if h.score > 0]


class PreserveOrder:
    def rank(self, question, hits):
        return hits
