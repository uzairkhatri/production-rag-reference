"""Opt-in authenticated application. Run with uvicorn app.tenant_api:create --factory."""
from contextlib import asynccontextmanager, contextmanager
import hmac
import json
import os
from pathlib import Path
import re

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import SpanKind, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from .config import settings
from .cost import estimate_usage
from .dense import Encoder
from .factory import build_generator
from .models import Citation, DocumentIn, QueryIn, QueryOut
from .persistent import TenantIndex
from .limits import Admission, BodyLimit, positive


def read_keys(path):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate tenant ID")
        return dict(pairs)

    entries = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique)
    if not entries or not isinstance(entries, dict):
        raise ValueError("Tenant configuration must be nonempty")
    keys = {}
    for tenant, token in entries.items():
        if (not isinstance(tenant, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", tenant)
                or not isinstance(token, str) or not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token)
                or tenant in keys or token in keys.values()):
            raise ValueError("Invalid or duplicate tenant configuration")
        keys[tenant] = token
    return keys


def create(*, encoder=None, generator=None, provider=None, dimensions=384):
    keys = read_keys(os.environ["RAG_TENANT_FILE"])
    path = os.environ["RAG_STORAGE_PATH"]
    if not path.strip():
        raise ValueError("Set a persistent RAG_STORAGE_PATH")
    if encoder is None:
        encoder = Encoder(os.environ["RAG_EMBED_DIR"], 256)
    if generator is None:
        if os.getenv("RAG_GENERATOR_PROVIDER", "local").lower() not in {"local", "semantic", "hybrid"}:
            raise ValueError("Tenant mode only supports local generators")
        generator = build_generator()
    owned = provider is None
    if owned:
        provider = TracerProvider()
        if os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    tracer = provider.get_tracer("production_rag")

    @asynccontextmanager
    async def lifespan(app):
        index = TenantIndex(path, keys, encoder, dimensions,
                            snapshots=os.getenv("RAG_SMALL_INDEX_SNAPSHOTS") == "1")
        app.state.index = index
        try:
            yield
        finally:
            index.close()
            if owned:
                provider.shutdown()

    app = FastAPI(title="Tenant RAG", lifespan=lifespan)
    admission = Admission()
    app.add_middleware(BodyLimit, maximum=positive("RAG_MAX_BODY_BYTES", 524288))
    scheme = HTTPBearer(auto_error=False)

    def authorize(credentials: HTTPAuthorizationCredentials | None = Depends(scheme)):
        supplied = credentials.credentials.encode() if credentials else b""
        matches = [name for name, secret in keys.items() if hmac.compare_digest(supplied, secret.encode())]
        if len(matches) != 1:
            raise HTTPException(401, "Invalid bearer token", headers={"WWW-Authenticate": "Bearer"})
        return matches[0]

    @contextmanager
    def span(name, request=None):
        options = {}
        if request is not None:
            options = dict(kind=SpanKind.SERVER,
                           context=TraceContextTextMapPropagator().extract(request.headers))
        with tracer.start_as_current_span(name, record_exception=False,
                                          set_status_on_exception=False, **options) as current:
            try:
                yield current
            except Exception:
                current.set_status(StatusCode.ERROR)
                raise

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/documents", status_code=201)
    def ingest(document: DocumentIn, request: Request, response: Response,
               tenant: str = Depends(authorize)):
        if not document.text.strip() or not document.id.strip():
            raise HTTPException(422, "Document ID and body must contain text")
        if len(document.text) > 100000 or len(document.title) > 500:
            raise HTTPException(413, "Document exceeds the ingestion limit")
        with admission.slot(tenant), span("rag.ingest", request) as current:
            count = app.state.index.ingest(tenant, document)
            current.set_attribute("rag.chunks", count)
            response.headers["X-Trace-Id"] = format(current.get_span_context().trace_id, "032x")
            return {"document_id": document.id, "chunks": count}

    @app.post("/query", response_model=QueryOut)
    def ask(payload: QueryIn, request: Request, response: Response, tenant: str = Depends(authorize)):
        if not payload.question.strip() or len(payload.question.encode()) > 2048:
            raise HTTPException(422, "Expected a nonblank question within 2048 bytes")
        with admission.slot(tenant), span("rag.query", request) as current:
            trace_id = format(current.get_span_context().trace_id, "032x")
            response.headers["X-Trace-Id"] = trace_id
            with span("rag.retrieve") as retrieval:
                hits = app.state.index.search(tenant, payload.question, payload.top_k)
                retrieval.set_attribute("rag.hits", len(hits))
            with span("rag.generate") as generation:
                result = generator.generate(payload.question, hits, settings.max_context_words)
                generation.set_attribute("rag.citations", len(result.used))
            citations = [Citation(document_id=h.chunk.document_id, title=h.chunk.title,
                                  source=h.chunk.source, chunk_id=h.chunk.id,
                                  excerpt=h.evidence[:240]) for h in result.used]
            words = sum(len(h.chunk.text.split()) for h in hits)
            return QueryOut(answer=result.text, citations=citations, trace_id=trace_id,
                            retrieved=len(hits), estimated_input_tokens=estimate_usage(words).estimated_input_tokens)
    return app
