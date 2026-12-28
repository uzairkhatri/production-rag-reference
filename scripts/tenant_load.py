"""Start an isolated loopback server twice. Never write to a user-supplied store."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import httpx


def run(root, count, workers):
    keys = {tenant: secrets.token_urlsafe(32) for tenant in ("north", "south")}
    keyfile = root / "keys.json"
    keyfile.write_text(json.dumps(keys))
    env = dict(os.environ, RAG_TENANT_FILE=str(keyfile), RAG_STORAGE_PATH=str(root / "store"),
               RAG_GENERATOR_PROVIDER="local", OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False) as client:
        def post(tenant, path, **body):
            return client.post(path, json=body, headers={
                "Authorization": "Bearer " + keys[tenant]}).raise_for_status().json()

        def query(i):
            tenant = ("north", "south")[i % 2]
            start = perf_counter()
            data = post(tenant, "/query", question="Which warehouse stores the archive?")
            elapsed = (perf_counter() - start) * 1000
            if (data["answer"] != f"The {tenant} warehouse stores the archive."
                    or [c["source"] for c in data["citations"]] != [tenant]):
                raise RuntimeError("Unexpected answer or source")
            return elapsed, data["trace_id"]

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
                    for tenant in keys:
                        post(tenant, "/documents", id="shared", title="Warehouse", source=tenant,
                             text=f"The {tenant} warehouse stores the archive.")
                else:
                    query(0)
                    query(1)
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        start = perf_counter()
                        results = list(pool.map(query, range(count)))
                        duration = perf_counter() - start
                    times = sorted(t for t, _ in results)
                    unique = len({trace for _, trace in results})
                    if unique != count:
                        raise RuntimeError("Duplicate trace IDs")
                    return dict(verified=count, workers=workers, restart_verified=True,
                                unique_traces=unique, requests_per_second=count/duration,
                                p50_ms=times[math.ceil(.5*count)-1], p95_ms=times[math.ceil(.95*count)-1])
            finally:
                proc.terminate()
                proc.wait(timeout=30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.requests < 2 or args.workers < 1:
        parser.error("Use at least two requests and one worker")
    with TemporaryDirectory() as temp:
        print(json.dumps(run(Path(temp), args.requests, args.workers), indent=2))
