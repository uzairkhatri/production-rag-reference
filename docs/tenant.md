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

The non-root container uses UID 10001. File-backed Compose secrets can retain host permissions. Make sure the mounted key file and model files are readable by that UID without exposing credentials to other host users. Preserve the volume across restarts. Back up and protect both documents and vectors. Use a single worker per storage directory. Docker Compose configuration was parsed with v2.39.4. The container itself still needs a Docker-host smoke test.

## Storage and telemetry

The API maps bearer tokens to preconfigured collections before reading or writing. A single document point stores all chunk vectors and text, so a shorter replacement overwrites the previous point. Qdrant ranks documents by maximum chunk cosine similarity. The service then selects the highest-scoring positive chunks across those documents. Database operations are serialized in the process. Do not change the embedding model for an existing index without reindexing.

The API uses local excerpt generation unless configured for semantic or hybrid generation with local QA files. It does not use the demo search switches. Requests to `/documents` and `/query` require authentication. The health route reports liveness without credentials. Before external exposure, provide TLS termination, request size and rate limits, managed identity, encrypted storage and operational recovery procedures.

Set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` to an authorized OTLP HTTP endpoint including `/v1/traces` to export spans. Without that setting the app installs no span exporter. Incoming W3C trace context links request and child spans. Successful data requests return `X-Trace-Id`. Application span attributes record counts and omit credentials, tenant names, queries and documents. Trace IDs supplied by callers are for correlation only. Configure sampling for your deployment.

## Verification

Run `python -m pytest -q tests/test_tenant.py` to exercise missing credentials, duplicate credentials, spoofed tenant fields, shorter replacements, failed embedding batches, concurrent reads and writes, restart behavior and OTLP export to a loopback receiver.

With the embedding directory configured, run `python -m scripts.tenant_load --requests 500 --workers 16`. It creates temporary credentials and storage, seeds two documents in separate tenants with the same ID, restarts a real Uvicorn process, checks each tenant and runs concurrent HTTP queries. It validates the answer, citation source and trace ID uniqueness. No user database is touched.

One run verified 500 responses and 500 distinct trace IDs. Median latency was 24.1 ms, p95 was 37.4 ms and throughput was about 631 requests per second. These are loopback observations with one short document per tenant, repeated questions, a warm model, no external exporter and no paid generation. They do not predict larger deployments or prove isolation against every failure mode.
