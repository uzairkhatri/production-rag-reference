"""Single-worker Qdrant store. A collection per configured tenant, a point per document."""
from dataclasses import asdict
from threading import RLock
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from qdrant_client import QdrantClient, models

from .ingestion import Chunk, chunk_document
from .retrieval import Hit


class TenantIndex:
    def __init__(self, path, tenants, encoder, dimensions=384):
        self.encoder = encoder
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
            self.client.upsert(name, points=[point], wait=True)
        return len(chunks)

    def search(self, tenant, question, top_k):
        name = self.collections[tenant]
        vector = self.encoder.embed([question])[0]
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
