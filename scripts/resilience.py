"""Isolated tenant HTTP load and simulated provider failures."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.tenant_load import run


def tenant_runs():
    import hashlib
    from contextlib import closing
    from qdrant_client import QdrantClient

    for file, expected in [
        ("tokenizer.json", "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"),
        ("model_quantized.onnx", "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1"),
    ]:
        if hashlib.sha256((Path(os.environ["RAG_EMBED_DIR"]) / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected model file {file}")
    for workers in (10, 50, 100):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            result = run(root, workers * 3, workers, 50, synchronized=True)
            with closing(QdrantClient(path=str(root / "store"))) as client:
                counts = [client.count("rag_" + tenant, exact=True).count for tenant in ("north", "south")]
            if counts != [50, 50]:
                raise RuntimeError("Persistence mismatch")
            yield dict(result, persistent_counts=counts)


def provider_runs():
    """Run the real SDK against a local mock transport. No provider network calls."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, Lock
    from time import perf_counter

    import httpx
    from openai import APIError, OpenAI
    from app.cost import BudgetExceeded, TokenWindow
    from app.ingestion import Chunk
    from app.openai_adapter import OpenAIGenerator
    from app.providers import ProviderPolicy
    from app.retrieval import Hit

    hits = [Hit(Chunk("one", "one", "test", "fixture", "The depot is in Oslo."), 1)]
    requests = []
    failures = []
    lock = Lock()

    def handler(request):
        body = json.loads(request.content)
        with lock:
            requests.append(len(body["input"].encode()) + body["max_output_tokens"])
            outcome = failures.pop(0) if failures else 200
        if outcome == "timeout":
            raise httpx.ReadTimeout("simulated", request=request)
        if outcome != 200:
            return httpx.Response(outcome, json={"error": {"message": "simulated"}},
                                  headers={"retry-after": "0"})
        return httpx.Response(200, json={"id": "resp_test", "object": "response",
            "output": [{"type": "message", "role": "assistant", "id": "msg_test",
                        "status": "completed", "content": [{"type": "output_text",
                        "text": "Oslo", "annotations": []}]}]})

    with httpx.Client(transport=httpx.MockTransport(handler), trust_env=False) as transport:
        sdk = OpenAI(api_key="test", base_url="https://provider.invalid/v1", http_client=transport)
        adapter = OpenAIGenerator(client=sdk, model="test", policy=ProviderPolicy(),
                                  budget=TokenWindow(100000))

        def call():
            if adapter.generate("Where is the depot?", hits, 64).text != "Oslo":
                raise RuntimeError("Wrong simulated response")

        scenarios = []
        for fault, count, expected, exhausted in [
            ("timeout", 1, 2, False), (429, 1, 2, False), (503, 1, 2, False),
            (503, 3, 3, True), (400, 1, 1, True),
        ]:
            failures[:] = [fault] * count
            requests.clear()
            start = perf_counter()
            failed = False
            try:
                call()
            except APIError:
                failed = True
            elapsed = round((perf_counter() - start) * 1000, 2)
            if failed != exhausted or len(requests) != expected or failures:
                raise RuntimeError(f"Unexpected retry outcome for {fault}")
            call()
            scenarios.append(dict(fault=str(fault), injected=count, attempts=expected,
                                  failed=failed, next_request_ok=True, elapsed_ms=elapsed))

        unit = requests[-1]
        now = [0.0]
        budget = TokenWindow(unit * 10, clock=lambda: now[0])
        adapter.budget = budget
        requests.clear()
        gate = Barrier(100, timeout=30)

        def attempt(_):
            gate.wait()
            try:
                call()
                return 1
            except BudgetExceeded:
                return 0

        with ThreadPoolExecutor(max_workers=100) as pool:
            accepted = sum(pool.map(attempt, range(100)))
        if accepted != 10 or requests != [unit] * 10 or budget.used != budget.limit:
            raise RuntimeError("Concurrent token reservation mismatch")
        now[0] = 60.0
        call()
        if budget.used != unit or len(requests) != 11:
            raise RuntimeError("Window did not recover")

        requests.clear()
        adapter.budget = TokenWindow(unit)
        failures[:] = [503]
        try:
            call()
        except BudgetExceeded:
            if requests != [unit]:
                raise RuntimeError("Unreserved retry reached the transport")
        else:
            raise RuntimeError("Retry bypassed the budget")
        return dict(scenarios=scenarios, concurrent_requests=100, accepted=accepted,
                    blocked=100-accepted, reservation_per_attempt=unit, limit=budget.limit,
                    window_recovered=True, unreserved_retry_blocked=True)


if __name__ == "__main__":
    from importlib.metadata import version
    import platform

    print(json.dumps(dict(python=platform.python_version(),
                          packages={k: version(k) for k in ("onnxruntime", "openai", "qdrant-client", "httpx")},
                          tenant=list(tenant_runs()), provider=provider_runs()), indent=2))
