"""Start an isolated loopback server twice. Never write to a user-supplied store."""
from contextlib import closing
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import secrets
import socket
from threading import Barrier
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import httpx


def fixture(tenant, number):
    cities = "Karachi London Istanbul Sydney Paris Lisbon Tokyo Taipei Oslo Dubai".split()
    goods = "books computers tools shoes lamps toys chairs tables carpets watches".split()
    colors = "red blue amber green white black purple pink yellow brown".split()
    label = f"{cities[number % 10]} {colors[number // 10 % 10]} {goods[number // 100]} archive"
    return dict(id=f"shared-{number}", title=label, source=f"{tenant}/{number}",
                text=f"The {tenant} warehouse stores the {label}.")


def run(root, count, workers, per_tenant=1, *, synchronized=False):
    if synchronized and (workers < 2 or count % workers):
        raise ValueError("Synchronized runs require full waves of at least two workers")
    keys = {tenant: secrets.token_urlsafe(32) for tenant in ("north", "south")}
    keyfile = root / "keys.json"
    keyfile.write_text(json.dumps(keys))
    env = dict(os.environ, RAG_TENANT_FILE=str(keyfile), RAG_STORAGE_PATH=str(root / "store"),
               RAG_GENERATOR_PROVIDER="local", OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="")
    # Give the isolated benchmark enough quota to measure retrieval rather than throttling.
    env.update(RAG_BURST=str(count + per_tenant + 4), RAG_MAX_INFLIGHT=str(workers),
               RAG_MAX_TOTAL_INFLIGHT=str(workers), RAG_REQUESTS_PER_MINUTE="600",
               RAG_MAX_BODY_BYTES="524288")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False) as client:
        def post(tenant, path, **body):
            return client.post(path, json=body, headers={
                "Authorization": "Bearer " + keys[tenant]}).raise_for_status().json()

        def query(i):
            tenant = ("north", "south")[i % 2]
            number = (i // 2) % per_tenant
            expected = fixture(tenant, number)
            question = f"Which warehouse stores the {expected['title']}?"
            start = perf_counter()
            data = post(tenant, "/query", question=question, top_k=1)
            elapsed = (perf_counter() - start) * 1000
            if len(data["citations"]) != 1:
                raise RuntimeError("Missing or unexpected citations")
            citation = data["citations"][0]
            prefix, index = citation["source"].split("/")
            if prefix != tenant or not 0 <= int(index) < per_tenant:
                raise RuntimeError("Unexpected tenant or document")
            actual = fixture(tenant, int(index))
            if (citation["title"] != actual["title"] or data["answer"] != actual["text"] or citation["excerpt"] != actual["text"]
                    or citation["document_id"] != actual["id"]):
                raise RuntimeError("Answer and source disagree")
            return elapsed, data["trace_id"], actual["id"] == expected["id"]

        for phase in ("seed", "reload"):
            proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.tenant_api:create",
                                     "--factory", "--port", str(port), "--no-access-log",
                                     "--log-level", "warning"], env=env)
            try:
                for _ in range(300):
                    if proc.poll() is not None:
                        raise RuntimeError("API startup failed")
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    sleep(.1)
                else:
                    raise RuntimeError("Readiness timed out")
                if phase == "seed":
                    for number in range(per_tenant):
                        for tenant in keys:
                            post(tenant, "/documents", **fixture(tenant, number))
                else:
                    if not query(0)[2] or not query(1)[2]:
                        raise RuntimeError("Restart probe failed")
                    if synchronized:
                        return waves(query, count, workers, per_tenant)
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        start = perf_counter()
                        results = list(pool.map(query, range(count)))
                        duration = perf_counter() - start
                    times = sorted(t for t, _, _ in results)
                    unique = len({trace for _, trace, _ in results})
                    if unique != count:
                        raise RuntimeError("Duplicate trace IDs")
                    return dict(verified=count, workers=workers, restart_verified=True,
                                documents=per_tenant * 2, correct_top1=sum(r[2] for r in results),
                                benchmark_burst=int(env["RAG_BURST"]),
                                unique_traces=unique, requests_per_second=count/duration,
                                p50_ms=times[math.ceil(.5*count)-1], p95_ms=times[math.ceil(.95*count)-1])
            finally:
                proc.terminate()
                proc.wait(timeout=30)


def waves(query, count, workers, per_tenant):
    """Launch synchronized client waves. Fail closed on mismatched tenant data."""
    results, errors, durations = [], {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, count, workers):
            starts = []
            barrier = Barrier(workers, action=lambda: starts.append(perf_counter()), timeout=30)

            def request(i):
                barrier.wait()
                try:
                    return query(i)
                except httpx.HTTPStatusError as exc:
                    return str(exc.response.status_code)
                except httpx.TransportError as exc:
                    return type(exc).__name__

            batch = list(pool.map(request, range(offset, offset + workers)))
            durations.append(perf_counter() - starts[0])
            for row in batch:
                if isinstance(row, str):
                    errors[row] = errors.get(row, 0) + 1
                else:
                    results.append(row)
    times = sorted(item[0] for item in results)
    if not times or len({item[1] for item in results}) != len(times):
        raise RuntimeError("No successes or duplicate trace IDs")
    for i in (0, 1):
        if not query(i)[2]:
            raise RuntimeError("Post-load probe failed")
    return dict(clients=workers, waves=len(durations), documents=2 * per_tenant,
                attempted=count, verified=len(times), errors=errors,
                error_rate=(count - len(times)) / count, restart_verified=True,
                post_load_probes=2, correct_top1=sum(item[2] for item in results),
                success_rps=round(len(times) / sum(durations), 2),
                p50_ms=round(times[math.ceil(.5 * len(times)) - 1], 2),
                p95_ms=round(times[math.ceil(.95 * len(times)) - 1], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--per-tenant", type=int, default=1, choices=range(1, 1001), metavar="1..1000")
    args = parser.parse_args()
    if args.requests < 2 or args.workers < 1:
        parser.error("Use at least two requests and one worker")
    with TemporaryDirectory() as temp:
        from qdrant_client import QdrantClient
        result = run(Path(temp), args.requests, args.workers, args.per_tenant)
        with closing(QdrantClient(path=str(Path(temp) / "store"))) as client:
            for tenant in ("north", "south"):
                if client.count("rag_" + tenant, exact=True).count != args.per_tenant:
                    raise RuntimeError("Stored document count mismatch")
        result["persistent_counts_verified"] = True
        print(json.dumps(result, indent=2))
