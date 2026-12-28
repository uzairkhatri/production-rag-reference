import json
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("qdrant_client")
pytest.importorskip("opentelemetry.sdk")

import numpy as np
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ALWAYS_ON
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.tenant_api import create, read_keys

KEYS = {"red": "r" * 40, "blue": "b" * 40}
QUESTION = {"question": "Find the archive"}


class FakeEncoder:
    def embed(self, texts):
        return [np.array([1., 0.]) for _ in texts]


def headers(name):
    return {"Authorization": "Bearer " + KEYS[name]}


def doc(text):
    return dict(id="same", title="Title", source="source", text=text)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    path = tmp_path / "keys.json"
    path.write_text(json.dumps(KEYS))
    monkeypatch.setenv("RAG_TENANT_FILE", str(path))
    monkeypatch.setenv("RAG_STORAGE_PATH", str(tmp_path / "index"))
    monkeypatch.setenv("RAG_GENERATOR_PROVIDER", "local")
    provider = TracerProvider(sampler=ALWAYS_ON)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    yield lambda: create(encoder=FakeEncoder(), provider=provider, dimensions=2), exporter
    provider.shutdown()


@pytest.mark.parametrize("raw", ["{}", "[]", '{"red":"short"}', json.dumps([["red", KEYS["red"]]]),
                                  json.dumps(dict(red=KEYS["red"], blue=KEYS["red"])),
                                  '{"red":"' + KEYS["red"] + '","red":"' + KEYS["blue"] + '"}'])
def test_bad_config(tmp_path, raw):
    path = tmp_path / "bad"
    path.write_text(raw)
    with pytest.raises(ValueError):
        read_keys(path)


def test_auth_and_identity(setup):
    factory, _ = setup
    with TestClient(factory()) as client:
        for path, body in [("/query", QUESTION), ("/documents", doc("secret"))]:
            for auth in [{}, {"Authorization": "Bearer invalid"}, {"X-Tenant": "red"}]:
                assert client.post(path, json=body, headers=auth).status_code == 401
        client.post("/documents", json=doc("secret"), headers=headers("red")).raise_for_status()
        result = client.post("/query", json=dict(QUESTION, tenant="red"),
                             headers={**headers("blue"), "X-Tenant": "red"}).json()
        assert result["retrieved"] == 0 and not result["citations"]
        assert client.post("/documents", json=doc("  "), headers=headers("red")).status_code == 422


def test_restart_and_shorten(setup):
    factory, _ = setup
    with TestClient(factory()) as client:
        response = client.post("/documents", json=doc("old " * 300), headers=headers("red"))
        assert response.json()["chunks"] == 3
        client.post("/documents", json=doc("blue"), headers=headers("blue")).raise_for_status()
        client.post("/documents", json=doc("new"), headers=headers("red")).raise_for_status()
    with TestClient(factory()) as client:
        for tenant, expected in [("red", "new"), ("blue", "blue")]:
            answer = client.post("/query", json=QUESTION, headers=headers(tenant)).json()
            assert answer["answer"] == expected and answer["retrieved"] == 1
            assert answer["citations"][0]["excerpt"] == expected


def test_threaded_reads_and_writes(setup):
    factory, _ = setup
    with TestClient(factory()) as client:
        def operation(i):
            tenant = ("red", "blue")[i % 2]
            client.post("/documents", json=doc(tenant + str(i)), headers=headers(tenant)).raise_for_status()
            row = client.post("/query", json=QUESTION, headers=headers(tenant)).json()
            assert row["answer"].startswith(tenant)
            assert row["retrieved"] == len(row["citations"]) == 1

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(operation, range(60)))


def test_trace_continuity_and_redaction(setup):
    factory, exporter = setup
    trace_id = "1" * 32
    with TestClient(factory()) as client:
        client.post("/documents", json=doc("sensitive-text"), headers=headers("red"))
        response = client.post("/query", json=QUESTION, headers={
            **headers("red"), "traceparent": f"00-{trace_id}-2222222222222222-01"})
        assert response.headers["X-Trace-Id"] == response.json()["trace_id"] == trace_id
    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert {"rag.ingest", "rag.query", "rag.retrieve", "rag.generate"} == set(spans)
    for stage in ("rag.retrieve", "rag.generate"):
        assert spans[stage].parent.span_id == spans["rag.query"].context.span_id
    serialized = str([s.to_json() for s in spans.values()])
    assert all(x not in serialized for x in ("sensitive-text", QUESTION["question"], KEYS["red"]))


def test_otlp_export_to_loopback(setup, monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    received = []

    class Collector(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            received.append(ExportTraceServiceRequest.FromString(raw))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_on")
    monkeypatch.delenv("OTEL_TRACES_SAMPLER_ARG", raising=False)
    for key in ["OTEL_EXPORTER_OTLP_HEADERS", "OTEL_EXPORTER_OTLP_TRACES_HEADERS",
                "OTEL_EXPORTER_OTLP_COMPRESSION", "OTEL_EXPORTER_OTLP_TRACES_COMPRESSION"]:
        monkeypatch.delenv(key, raising=False)
    with HTTPServer(("127.0.0.1", 0), Collector) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            endpoint = f"http://127.0.0.1:{server.server_port}/v1/traces"
            monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", endpoint)
            with TestClient(create(encoder=FakeEncoder(), dimensions=2)) as client:
                client.post("/query", json=QUESTION, headers=headers("red")).raise_for_status()
        finally:
            server.shutdown()
            thread.join()
    spans = [span for batch in received for resource in batch.resource_spans
             for scope in resource.scope_spans for span in scope.spans]
    assert {s.name for s in spans} == {"rag.query", "rag.retrieve", "rag.generate"}
    assert len({s.trace_id for s in spans}) == 1


def test_failed_replacement_preserves_previous_version(setup, monkeypatch):
    factory, _ = setup
    with TestClient(factory(), raise_server_exceptions=False) as client:
        client.post("/documents", json=doc("original"), headers=headers("red")).raise_for_status()
        with monkeypatch.context() as patch:
            patch.setattr(FakeEncoder, "embed", lambda *_: [])
            failed = client.post("/documents", json=doc("replacement"), headers=headers("red"))
            assert failed.status_code == 500
        result = client.post("/query", json=QUESTION, headers=headers("red")).json()
        assert result["answer"] == "original"


def test_quota_shared_by_routes_and_scoped_by_tenant(setup, monkeypatch):
    factory, _ = setup
    monkeypatch.setenv("RAG_BURST", "1")
    monkeypatch.setenv("RAG_REQUESTS_PER_MINUTE", "1")
    monkeypatch.setenv("RAG_MAX_BODY_BYTES", "256")
    with TestClient(factory()) as client:
        oversized = client.post("/documents", json=doc("x" * 300), headers=headers("red"))
        assert oversized.status_code == 413
        client.post("/documents", json=doc("test"), headers=headers("red")).raise_for_status()
        blocked = client.post("/query", json=QUESTION, headers=headers("red"))
        assert blocked.status_code == 429 and int(blocked.headers["retry-after"]) > 0
        assert client.get("/health").status_code == 200
        assert client.post("/query", json=QUESTION, headers=headers("blue")).status_code == 200
