# Production RAG Reference

**A runnable Python reference for inspecting a RAG pipeline before connecting a model provider.**

[![CI](https://github.com/uzairkhatri/production-rag-reference/actions/workflows/ci.yml/badge.svg)](https://github.com/uzairkhatri/production-rag-reference/actions/workflows/ci.yml)
[![Retrieval gate](https://github.com/uzairkhatri/production-rag-reference/actions/workflows/rag-evaluation.yml/badge.svg)](https://github.com/uzairkhatri/production-rag-reference/actions/workflows/rag-evaluation.yml)

Ingest a document, retrieve and rerank its chunks, return source citations, and run a retrieval regression gate. The default path runs locally without an API key, model download, vector database, or paid service.

This demonstrates **production-oriented design decisions**, not a production-ready deployment. The default generator is an **excerpt explorer**. It copies passages and can include irrelevant text.

For factual questions, [compare refusal settings](docs/refusal.md). With BM25 on 100 unsupported questions, local excerpts declined 4, the semantic reader declined 86 and a stricter reader declined 88. The stricter reader also lost one exact sourced answer on 100 supported questions.

[Engineering review and verification limits](docs/engineering-review.md)

## Try it locally

Requires Git and Python 3.10 or newer. Run from the repository root. Start a fresh server in **local** mode; the walkthrough writes one public sample document into its in-memory index.

### Windows PowerShell

```powershell
git clone https://github.com/uzairkhatri/production-rag-reference.git
cd production-rag-reference
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
$env:RAG_GENERATOR_PROVIDER = "local"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, open the same repository directory and run:

```powershell
.\.venv\Scripts\python.exe scripts/demo.py
```

<details>
<summary>macOS / Linux</summary>

```bash
git clone https://github.com/uzairkhatri/production-rag-reference.git
cd production-rag-reference
python3 -m venv .venv
.venv/bin/python -m pip install -e .
RAG_GENERATOR_PROVIDER=local .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, open the same repository directory and run:

```bash
.venv/bin/python scripts/demo.py
```

</details>

The walkthrough prints actual JSON responses and checks ingestion, a citation to the sample document, a UUID trace ID, and zero-evidence abstention. Success ends with:

```text
PASS: ingestion, source citation, trace ID, and zero-evidence abstention
```

Explore the API at [localhost:8000/docs](http://127.0.0.1:8000/docs). If port 8000 is occupied, use another port in both the server command and `scripts/demo.py --port 8001`. Stop with Ctrl+C; documents are not persisted.

See the [walkthrough](docs/demo.md) for individual requests and what each response proves.

## Resilience under load

[Compare the optional tenant snapshots](docs/snapshots.md). At 100 clients, mean throughput rose from 173 to 299 requests per second across two runs per setting on small, warmed collections.

[Reproduce the benchmark](docs/resilience.md) or inspect [the measurements](evals/resilience.json). Across 480 synthetic tenant queries after restart, p95 rose from 46 ms at 10 clients to 384 ms at 100 clients. A separate provider simulation tested retry limits, recovery and concurrent token reservations.

## Persistent tenant API

[Run the authenticated API](docs/tenant.md) with embedded Qdrant, local MiniLM embeddings, separate tenant collections and OpenTelemetry. The Compose file starts this service on loopback. The original `app.main` demo remains unauthenticated and in memory.

After a process restart, 16 local clients queried 1,000 synthetic documents across two tenants. All 1,000 first results matched the expected document and tenant. Median response time was 230 ms, p95 was 289 ms and throughput was 69 requests per second. The queries repeat document titles and the benchmark raises the rate limit. [Review the workload and its limits](docs/tenant.md#verification).

## Compare search backends

[300 external questions](docs/paragraphs.md) exposed a refusal problem. BM25 placed the right passage first for 136 of 150 supported questions, up from 125. Both methods still returned excerpts for 142 of 150 unsupported questions. Set `RAG_SEARCH=bm25` to try the alternative in the demo API.

[Run the search benchmark](docs/search.md) with local embeddings, keyword and vector fusion, or a cross-encoder reranker. On a 60-paragraph index, the reranker put the labelled source first for 40/40 held-out answerable queries, compared with 39/40 for embeddings alone. Median search latency was 228 ms and 2.8 ms respectively in this run.

On our engineering examples all four search modes produced the same exact-source count with hybrid generation (20/26). The default stays unchanged. [Inspect the rankings](evals/search-decisions.csv).

## Replay all 40 questions offline

After installation, run `python -m scripts.replay` from the repository root and open `reports/replay.html`. Compare the highest-ranked document with the local response, inspect refusal reasons and inspect the two questions whose sources rank below first place. The file contains the example data and needs no server or API key.

![Replay of a refusal, a supported response and a retrieval failure](docs/assets/replay.gif)

## Hybrid answers for engineering questions

[Try hybrid mode](docs/hybrid.md) to combine short factual answers with cited procedural excerpts. On the 26 supported engineering questions it returned 20 answers with exactly the expected sources, including both two-document cases. It declined the other six. Source selection alone does not establish correctness.

On 1,000 fresh SQuAD questions, hybrid declined 412 of 500 unsupported questions, compared with 408 for semantic mode. Semantic mode produced nine more exact matches. Both remain optional. [Compare the decisions](evals/hybrid-decisions.csv).

## When should the system decline?

[Try the optional local QA model](docs/semantic.md) for short factual answers. We compared both generators on 1,000 SQuAD 2.0 questions with the corresponding paragraph supplied.

| Decision | Default excerpts | Local QA model |
| --- | ---: | ---: |
| Unsupported questions declined | 29/500 | 407/500 |
| Supported questions receiving text | 473/500 | 455/500 |
| Median generation time on the test CPU | 0.017 ms | 37.2 ms |

The model exactly matched a reference on 395 of 500 supported questions. With retrieval on our engineering fixtures it returned text for only 12 of 26 answerable questions. The excerpt generator remains the default. [Review individual decisions](evals/semantic-decisions.csv).

### Earlier exploratory sample

The current generator declined 14/14 unsupported questions in our local suites and **0/6 on a separate public sample** with the original paragraphs supplied. A stricter overlap filter also blocked five supported examples, so it remains experimental. [Reproduce the external check](docs/external-check.md).

## Why this exists

A plausible answer alone does not tell you whether retrieval found the right evidence or whether a change broke the pipeline. This reference separates those responsibilities so they can be inspected and tested independently.

| Engineering question | What you can inspect here |
| --- | --- |
| Where did an answer come from? | Source metadata carried from chunks into response citations |
| Which component selected the evidence? | Separate retrieval and reranking implementations |
| Did retrieval regress? | A labelled fixture, Recall@5 / MRR, and a failing exit code |
| What happens with insufficient evidence? | Zero-context abstention plus a limited value-presence guard for numeric/version questions |
| Where does a model provider belong? | A generator interface and optional OpenAI adapter |
| How can a request be identified? | A response trace ID and application logging calls |

## Architecture

```text
Document + source metadata
          |
     Word chunking
          |
 In-memory lexical retrieval -> Lexical reranking
                                      |
                             Context selection
                                      |
                         Generator (local / optional OpenAI)
                                      |
                         Answer + citations + trace ID

Labelled queries -> retrieval + reranking -> Recall@5 / MRR -> CI gate
```

| Boundary | Current implementation | Deliberate tradeoff |
| --- | --- | --- |
| Ingestion | Word chunks with overlap and source metadata | Text payloads only; no PDF loader or ingestion queue |
| Retrieval | Token overlap plus cosine similarity over token-frequency vectors | The default is deterministic. Optional MiniLM and fusion modes require model files |
| Reranking | Lexical overlap with chunk title and text | Optional cross-encoder adds CPU latency |
| Local generation | Concatenated source excerpts, limited by a word budget | Exercises the contract without model quality or API cost |
| Optional generation | Local semantic and hybrid modes, plus an OpenAI adapter | Only the OpenAI adapter needs provider credentials |
| Evaluation | Two regression suites with 40 questions and per-case floors | Exercises competing evidence and failure cases; not a production accuracy benchmark |

The name `InMemoryHybridRetriever` refers to the two lexical scoring signals above, not a vector database. Interfaces live in [app/ports.py](app/ports.py); composition is in [app/service.py](app/service.py) and [app/factory.py](app/factory.py). Set `RAG_SEARCH` to select a [search backend](docs/search.md) for the demo API.

## Verify it

Windows PowerShell, from the repository root:

```powershell
$env:RAG_GENERATOR_PROVIDER = "local"
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/run_eval.py --baseline evals/baseline.json --min-abstention 0.80 --output reports/evaluation.json --summary-output reports/evaluation.md
```

On macOS / Linux, set `export RAG_GENERATOR_PROVIDER=local` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

The original suite contains 8 direct questions, 8 paraphrases, 2 multi-document questions, and 6 unsupported questions. Two topic-overlapping distractor documents compete with the runbooks. Current measured results:

| Measure | Result |
| --- | --- |
| Recall@5, answerable questions only | 1.0000 |
| MRR, answerable questions only | 0.9278 |
| Unsupported questions correctly rejected | 6 / 6 (previously 1 / 6) |
| Answerable questions not rejected | 18 / 18 |

The shared [value evidence guard](docs/evidence-check.md) rejects recognized price, percentage, quantity, and version requests when a matching value is absent from relevant, budgeted context. It runs before local generation or an optional provider call. A second suite of 16 newly authored questions preserves 8/8 supported answers and rejects 8/8 unsupported questions, versus 0/8 with the old generator. These are additional regression examples, not an independently held-out benchmark.

Across the two suites, all 26 supported answers passed [required phrase and source checks](docs/evaluation-gate.md). The budget source ranks fifth and the provider source ranks second. A passage can contain the expected words and still contradict the intended answer. The guard also checks specific founder, headquarters and launch questions. Other phrasings can bypass these patterns.

CI runs both suites, requires Recall@5 and MRR of at least 0.80, and rejects individual regressions against strengthened baselines. It also requires unsupported abstention of at least 0.80 on the original suite and 0.75 on the additional suite. Reports include known failures and evidence-check reasons. To demand correct abstention on every unsupported question, add `--min-abstention 1`; both current suites pass that check.

Tests cover metrics, invalid fixtures, threshold validation, baseline compatibility, per-case regression detection, deliberately broken retrieval/abstention, the API walkthrough, and existing pipeline behaviors. CI runs tests on Python 3.10-3.13 and the evaluation gate on pull requests and main. See [evaluation commands and baseline review](docs/evaluation-gate.md).

## Limits to understand before deployment

- **Default demo API** — `app.main` has no authentication, tenant isolation, rate limits, durable storage or document deletion API. Keep the demo bound to loopback. Multiple workers do not share an index.
- **Citations are metadata, not factual verification:** a cited chunk does not prove each claim follows from it. Mixed relevant and irrelevant chunks can both enter the answer. Token-overlap grounding is only a heuristic.
- **Abstention remains heuristic:** English numeric/version requests get a value-presence check, not semantic verification. Unrecognized forms retain lexical behavior. Unsupported questions can still receive text; supported questions with unfamiliar wording can be rejected.
- **Budgets are approximate:** token usage is estimated from words before filtering/trimming, not measured provider usage. The word budget does not enforce provider token or spending limits.
- **Observability** — The demo uses trace IDs and logs. The separate tenant API supports optional OpenTelemetry export.
- **Provider behavior needs deployment testing:** offline tests do not validate live output, billing, timeouts, or every SDK error/retry path.
- **Document updates** — Ingesting an existing document ID replaces all its chunks. Submit the full replacement in one request.

Before using this pattern with real users, add representative positive and negative evaluation cases, persistent access-controlled retrieval, bounded resource usage, and application-specific security and failure tests.

## Explore the code and decisions

- [End-to-end walkthrough](docs/demo.md)
- [Architecture and boundaries](docs/architecture.md)
- [Retrieval gate and limitations](docs/evaluation-gate.md)
- [Measured results and known failures](docs/evaluation-results.md)
- [Value evidence guard and before/after results](docs/evidence-check.md)
- [Evaluation strategy](docs/evaluation.md)
- [Provider interfaces](docs/provider-boundaries.md)
- [Optional OpenAI setup](docs/openai-provider.md)

`.env.example` documents provider settings; the application does **not** automatically load `.env` files. Set environment variables explicitly before starting the server. Local mode needs no credentials.

## Apply the checks to your own RAG system

Start with two questions: one that your documents clearly answer and one that they don’t. Check whether the answer is supported by the retrieved text before treating a citation as a pass. The [production RAG checklist](https://uzairkhatri.com/insights/rag-production-checklist/) turns that exercise into a review for retrieval, evaluation, and failure handling. The [reference case study](https://uzairkhatri.com/work/production-rag/) explains what the synthetic results do and do not prove, and the [production AI systems architecture](https://uzairkhatri.com/services/ai-systems/) overview covers moving from a local prototype to a governed live workload.

Built by [Uzair Khatri](https://uzairkhatri.com). Licensed under [MIT](LICENSE).
