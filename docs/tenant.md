# Persistent tenant API

This optional FastAPI entry point uses embedded Qdrant and a local MiniLM encoder. It is a single-worker reference deployment. The existing `app.main:app` remains an unauthenticated in-memory demo. Never expose that demo as the tenant service.

## Local setup

From the repository root, download the embedding files using the [search setup](search.md#setup) and set `RAG_EMBED_DIR` to the directory containing the verified tokenizer and model. The ranker is unnecessary. Create a private directory and two test credentials in a new file. Keep the directory outside the repository.

```bash
python -m pip install -e '.[tenant,dev]'
private=$(mktemp -d)
export RAG_TENANT_FILE="$private/tenants.json"
export RAG_STORAGE_PATH="$private/index"
python - <<'PY'
import json, os, secrets
with open(os.environ["RAG_TENANT_FILE"], "x") as f:
    json.dump({name: secrets.token_urlsafe(32) for name in ("north", "south")}, f)
PY
python -m uvicorn app.tenant_api:create --factory --host 127.0.0.1 --workers 1 --no-access-log
```

The temporary directory is for evaluation. Use durable protected storage for important data. Keep tenant names stable because they identify collections. Changing a bearer token and restarting rotates credentials. Reusing a former tenant name grants access to that collection's stored data. A token permits both ingestion and querying for its tenant. There is no within-tenant document ACL.

From the same shell after starting the server in the background, or from another shell with the same tenant file variable, try a write and a read.

```python
import json, os, httpx
from pathlib import Path

keys = json.loads(Path(os.environ["RAG_TENANT_FILE"]).read_text())
with httpx.Client(base_url="http://127.0.0.1:8000") as client:
    def auth(name):
        return {"Authorization": "Bearer " + keys[name]}

    client.post("/documents", headers=auth("north"), json={
        "id": "guide", "title": "Warehouse", "source": "manual",
        "text": "The north warehouse stores the archive."
    }).raise_for_status()
    for tenant in ("north", "south"):
        response = client.post("/query", headers=auth(tenant),
                               json={"question": "Which warehouse stores the archive?"})
        print(tenant, response.raise_for_status().json())
```

## Compose

Set the two absolute paths `RAG_TENANT_FILE` and `RAG_EMBED_DIR` in the host shell. Run `docker compose config --quiet` and `docker compose up --build` instead of local Uvicorn. The service binds port 8000 to localhost, mounts the embedding files read-only and stores the index in the named storage volume. The local shell's `RAG_STORAGE_PATH` is unused by Compose.

The non-root container uses UID 10001. File-backed Compose secrets can retain host permissions. Make sure the mounted key file and model files are readable by that UID without exposing credentials to other host users. Preserve the volume across restarts. Back up and protect both documents and vectors. Use a single worker per storage directory. Docker Compose configuration was parsed with v2.39.4. The [hosted Docker test](https://github.com/uzairkhatri/production-rag-reference/actions/runs/52350305126) built the image, recreated the container and verified both tenants’ responses using the retained volume.

## Storage and telemetry

The API maps bearer tokens to preconfigured collections before reading or writing. A single document point stores all chunk vectors and text, so a shorter replacement overwrites the previous point. Qdrant ranks documents by maximum chunk cosine similarity. The service then selects the highest-scoring positive chunks across those documents. Database operations are serialized in the process. Do not change the embedding model for an existing index without reindexing.

The API uses local excerpt generation unless configured for semantic or hybrid generation with local QA files. It does not use the demo search switches. Requests to `/documents` and `/query` require authentication. The health route reports liveness without credentials. Before external exposure, provide TLS termination, upstream connection limits, managed identity, encrypted storage and operational recovery procedures.

Set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` to an authorized OTLP HTTP endpoint including `/v1/traces` to export spans. Without that setting the app installs no span exporter. Incoming W3C trace context links request and child spans. Successful data requests return `X-Trace-Id`. Application span attributes record counts and omit credentials, tenant names, queries and documents. Trace IDs supplied by callers are for correlation only. Configure sampling for your deployment.

## Process limits

| Variable | Default | Scope |
| --- | ---: | --- |
| RAG_MAX_BODY_BYTES | 524288 | Raw POST bytes before JSON parsing, including streamed bodies |
| RAG_REQUESTS_PER_MINUTE | 600 | Refill rate per tenant |
| RAG_BURST | 100 | Initially available requests per tenant |
| RAG_MAX_INFLIGHT | 8 | Concurrent operations per tenant |
| RAG_MAX_TOTAL_INFLIGHT | 16 | Concurrent operations per worker |

All values must be positive integers. Uploads and queries share the same tenant allowance. An oversized body returns HTTP 413. Rate and concurrency refusals return HTTP 429 with a Retry-After header. Admission occurs after authentication and input validation. The health endpoint consumes no quota. Buckets reset on restart. These process-local limits do not control total storage, client connection count or incoming traffic before requests reach the app.

## Verification

Run `python -m pytest -q tests/test_tenant.py tests/test_limits.py` to check authentication, replacement, concurrency, quota refill, streamed body rejection, exception cleanup and trace export to a loopback receiver.

With the embedding directory configured, run the following from the repository root.

```bash
python -m scripts.tenant_load --per-tenant 500 --requests 1000 --workers 16
```

The script creates separate temporary credentials and storage. It ingests 500 short synthetic documents per tenant using identical IDs across tenants. It restarts Uvicorn, warms both tenants, issues one lookup per document and checks answers, citations, source ownership and unique trace IDs. It reopens Qdrant after server shutdown to verify collection counts. The test reserves a burst of 1,504 tokens per tenant and raises each concurrency cap to 16, isolating retrieval performance from throttling.

[Recorded results](../evals/tenant-load.json) show 1,000 expected top results, 1,000 distinct trace IDs and 500 persisted points in each collection. Median latency was 230 ms, p95 was 289 ms and throughput was 69.1 queries per second. This is one loopback run with title-matching questions, a warm MiniLM encoder, local excerpt generation and no external exporter. Each query searches one 500-document tenant collection. It measures neither general question-answer accuracy nor capacity on longer documents. The earlier 631 requests per second result used only one document per tenant.

### Container check

With Docker Compose v2 available, port 8000 free and `RAG_EMBED_DIR` set, run `python scripts/compose_smoke.py`. This builds a disposable Compose project, writes the same ID to two tenant collections, recreates the container, checks both responses and removes only that random project and its test volume. It uses temporary credentials and disables external trace export.
