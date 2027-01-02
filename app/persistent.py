"""Single-worker Qdrant store. A collection per configured tenant, a point per document."""
from collections import OrderedDict
from dataclasses import asdict
from threading import RLock
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .ingestion import Chunk, chunk_document
from .retrieval import Hit


class TenantIndex:
    def __init__(self, path, tenants, encoder, dimensions=384, *, snapshots=False):
        self.encoder = encoder
        self.snapshots = OrderedDict() if snapshots else None
        self.lock = RLock()
        self.client = QdrantClient(path=str(path), force_disable_check_same_thread=True)
        self.collections = {tenant: "rag_" + tenant for tenant in tenants}
        try:
            for name in self.collections.values():
                if not self.client.collection_exists(name):
                    self.client.create_collection(
                        name, vectors_config=models.VectorParams(
                            size=dimensions, distance=models.Distance.COSINE,
                            multivector_config=models.MultiVectorConfig(
                                comparator=models.MultiVectorComparator.MAX_SIM)))
        except Exception:
            self.close()
            raise

    def close(self):
        with self.lock:
            if self.snapshots is not None:
                self.snapshots.clear()
            self.client.close()

    def ingest(self, tenant, doc):
        name = self.collections[tenant]
        chunks = chunk_document(doc)
        if not chunks:
            raise ValueError("Document contains no words")
        vectors = self.encoder.embed([c.title + " " + c.text for c in chunks])
        if len(vectors) != len(chunks):
            raise RuntimeError("Incomplete embedding batch")
        point = models.PointStruct(
            id=str(uuid5(NAMESPACE_URL, doc.id)),
            vector=[v.tolist() for v in vectors],
            payload={"chunks": [asdict(c) for c in chunks]})
        with self.lock:
            if self.snapshots is not None:
                self.snapshots.pop(name, None)
            self.client.upsert(name, points=[point], wait=True)
        return len(chunks)

    def _load(self, name):
        # Caller owns the store lock. Only single-vector documents qualify.
        count = self.client.count(name, exact=True).count
        if not 0 < count <= 128:
            return None
        chunks, vectors = [], []
        offset = None
        while True:
            page, offset = self.client.scroll(name, limit=8, offset=offset,
                                              with_payload=True, with_vectors=True)
            for point in page:
                if len(point.vector) != 1 or len(point.payload["chunks"]) != 1:
                    return None
                chunks.append(Chunk(**point.payload["chunks"][0]))
                vectors.append(point.vector[0])
            if offset is None:
                break
        if len(chunks) != count:
            return None
        matrix = np.asarray(vectors, dtype=np.float64)
        matrix.flags.writeable = False
        return tuple(chunks), matrix

    def _snapshot(self, name):
        if self.snapshots is None:
            return None
        with self.lock:
            if name not in self.snapshots:
                self.snapshots[name] = self._load(name)
                if len(self.snapshots) > 4:
                    self.snapshots.popitem(last=False)
            self.snapshots.move_to_end(name)
            return self.snapshots[name]

    def search(self, tenant, question, top_k):
        name = self.collections[tenant]
        vector = self.encoder.embed([question])[0]
        snapshot = self._snapshot(name)
        if snapshot is not None:
            chunks, matrix = snapshot
            scores = np.einsum("ij,j->i", matrix, vector)
            hits = [Hit(chunk, float(score)) for chunk, score in zip(chunks, scores) if score > 0]
            return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:top_k]
        with self.lock:
            points = self.client.query_points(
                name, query=[vector.tolist()], limit=top_k,
                with_payload=True, with_vectors=True).points
        hits = []
        for point in points:
            for chunk, stored in zip(point.payload["chunks"], point.vector, strict=True):
                score = float(np.dot(vector, stored))
                if score > 0:
                    hits.append(Hit(Chunk(**chunk), score))
        return sorted(hits, key=lambda h: (-h.score, h.chunk.id))[:top_k]
