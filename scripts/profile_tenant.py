"""Measure retrieval stages directly on the same synthetic tenants as the HTTP test."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from statistics import mean
from tempfile import TemporaryDirectory
from threading import RLock, local
from time import perf_counter

from app.dense import Encoder
from app.models import DocumentIn
from app.persistent import TenantIndex
from scripts.tenant_load import fixture


class TimedLock:
    def __init__(self):
        self.lock = RLock()
        self.thread = local()

    def __enter__(self):
        start = perf_counter()
        self.lock.acquire()
        self.thread.wait = getattr(self.thread, "wait", 0) + (perf_counter() - start)

    def __exit__(self, *args):
        self.lock.release()


def profile(snapshots):
    with TemporaryDirectory() as root:
        encoder = Encoder(os.environ["RAG_EMBED_DIR"], 256)
        with closing(TenantIndex(root, ["north", "south"], encoder, snapshots=snapshots)) as index:
            for tenant in index.collections:
                for i in range(50):
                    index.ingest(tenant, DocumentIn(**fixture(tenant, i)))
            for tenant in index.collections:
                index.search(tenant, "Find the archive", 1)
            lock = TimedLock()
            index.lock = lock
            original = encoder.embed

            def timed(texts):
                start = perf_counter()
                result = original(texts)
                lock.thread.embed = perf_counter() - start
                return result

            encoder.embed = timed

            def run(i):
                tenant = ("north", "south")[i % 2]
                expected = fixture(tenant, i // 2 % 50)
                question = f"Which warehouse stores the {expected['title']}?"
                lock.thread.wait = 0
                start = perf_counter()
                hit = index.search(tenant, question, 1)[0]
                elapsed = perf_counter() - start
                if hit.chunk.source != expected["source"]:
                    raise RuntimeError("Unexpected source")
                return elapsed, lock.thread.embed, lock.thread.wait

            rows = []
            for workers in (1, 32):
                with ThreadPoolExecutor(workers) as pool:
                    times = list(pool.map(run, range(200)))
                total, embed, wait = [round(mean(column) * 1000, 3) for column in zip(*times)]
                rows.append(dict(snapshots=snapshots, workers=workers, calls=len(times),
                                 mean_ms=total, embedding_ms=embed, lock_wait_ms=wait))
            index.lock = lock.lock
            return rows


if __name__ == "__main__":
    print(json.dumps(profile(False) + profile(True), indent=2))
