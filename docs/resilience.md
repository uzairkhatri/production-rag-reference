# Resilience under concurrent requests

In the recorded run, throughput rose only 6% from 10 to 100 clients while p95 latency grew more than eightfold. All 480 measured requests returned the expected tenant, answer and document. These results describe a small loopback workload with a single worker.

## Authenticated tenant API

| Synchronized clients | Queries | Successful queries/s | Median ms | p95 ms | HTTP or transport errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 30 | 250.58 | 33.02 | 45.87 | 0 |
| 50 | 150 | 256.69 | 167.54 | 205.30 | 0 |
| 100 | 300 | 266.56 | 331.64 | 383.67 | 0 |

Each level creates a temporary store, starts Uvicorn, writes 50 documents per tenant with shared IDs, stops the process cleanly and reopens the same Qdrant store in a new process. Two probes run before three synchronized client waves and two after. Both collections contained exactly 50 documents after shutdown at every level. The script aborts on unexpected tenant data, answer and citation disagreement, missing responses in the probes or duplicate trace IDs.

The client checks titles, sources, document IDs, excerpts and answers. Queries repeat synthetic titles. The service uses MiniLM and local excerpts. A barrier releases clients together, but server queueing and the index lock can serialize work. The fixture raises admission limits to accommodate each wave. These measurements exclude startup, ingestion, probes and client pool creation. Latencies use nearest ranks over successful requests. Throughput divides successes by total wave time. A preliminary run reached 397 ms p95 at 100 clients. Expect machine and scheduling differences.

This does not establish isolation across all possible inputs, sustained capacity, crash recovery during writes or performance under the default admission limits.

## Separate provider simulation

The authenticated tenant service only permits local generation. These scenarios exercise the demo's OpenAI adapter through the actual SDK and HTTPX mock transport. No live provider calls, credentials or billing are involved.

| Simulated fault | Attempts | Result |
| --- | ---: | --- |
| One read timeout, 429 or 503 | 2 per scenario | Recovered |
| Three successive 503 responses | 3 | Error surfaced at retry limit |
| One 400 response | 1 | Failed immediately |

A clean follow-up request succeeded in every case. The timeout is an injected exception. Timings in [the raw report](../evals/resilience.json) include SDK initialization and backoff and cannot predict provider latency. SDK automatic retries are disabled so the adapter can reserve capacity for each attempt. The configured timeout applies per attempt. The retry count defaults to two and accepts 0 through 10. Numeric server retry delays over 30 seconds stop retries.

## Concurrent budget

Set `RAG_PROVIDER_TPM` to a positive integer for the optional OpenAI adapter. It is disabled when unset. Each attempt reserves the UTF-8 prompt byte count plus the requested output token maximum under a lock. The reservation stays charged for 60 seconds even on a timeout. This conservative proxy excludes provider framing and hidden overhead and cannot enforce an exact billed spend. It is shared by callers of one generator, resets on restart and does not coordinate replicas.

With a 2,960-unit limit and 296 units per attempt, 10 of 100 simultaneous requests reached the mock transport. The other 90 were rejected. The demo maps exhausted reservations to HTTP 429. Advancing a test clock 60 seconds restored capacity. In a separate one-attempt window, a 503 consumed the only reservation and the retry never reached the transport.

## Reproduce

Use Python 3.12 in a virtual environment. From the repository root, run the following in Bash. The runner verifies both model file hashes before starting the server. No existing tenant store is used.

```bash
python -m pip install -e '.[tenant,dev]'
export RAG_EMBED_DIR="$(mktemp -d)"
base=https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9
curl -fsSL "$base/tokenizer.json" -o "$RAG_EMBED_DIR/tokenizer.json"
curl -fsSL "$base/onnx/model_quantized.onnx" -o "$RAG_EMBED_DIR/model_quantized.onnx"
TOKENIZERS_PARALLELISM=false python -m scripts.resilience > repeat.json
python -m pytest -q tests/test_resilience.py
```

Inspect `errors`, `verified` and `correct_top1` even after a successful run. Ordinary HTTP and transport errors are recorded so partially failed runs remain visible.
