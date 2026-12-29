# Local retrieval comparison

> Historical measurements precede the answer and source checks. See the [current evaluation](../README.md#verify-it) for updated local results.

Choose a search backend independently of the generator. The original lexical implementation stays active unless you set `RAG_SEARCH`.

| Mode | Ranking | Correct source first | Recall@5 | MRR@5 | Median search |
| --- | --- | ---: | ---: | ---: | ---: |
| local | Existing lexical search and reranker | 37/40 | 97.5% | 0.950 | 2.50 ms |
| dense | MiniLM cosine similarity | 39/40 | 100% | 0.983 | 2.81 ms |
| fusion | Reciprocal rank fusion of BM25 and cosine | 38/40 | 100% | 0.975 | 2.74 ms |
| rerank | Fusion followed by MS MARCO pair scoring | 40/40 | 100% | 1.000 | 228.38 ms |

The first three metrics use the 40 held-out supported queries. Median timings cover all 80 held-out searches in a single CPU run, excluding index building, model loading and generation. Timing varies with machine load. The small sample and corpus cannot establish general superiority. No model API calls were made.

## What the scores mean

The benchmark indexes 60 SQuAD 2.0 development paragraphs as individual documents. It excludes paragraphs associated with the prior two 1,000-question evaluations and the earlier sample. Seed 314 selects passages of at most 240 words with both labels, then one question per label per passage. The first 20 paragraphs supply calibration queries and the remaining 40 supply test queries. All 60 paragraphs are searchable throughout.

A supported question has one labelled source. An unsupported label applies to the original paragraph, so a different paragraph could still contain an answer. Ranking the correct paragraph first does not establish answer accuracy.

The optional gate uses the minimum top raw cross-encoder logit among the 20 supported calibration queries. This threshold (about -4.496) rejected one supported and one unsupported test query. It also blocked four supported and five unsupported engineering questions. **Leave the gate disabled** unless your own labels justify it. A relevance score is not a calibrated probability of answerability. The table reports ungated rankings.

## Engineering fixtures

All modes put a relevant source first for 24 of 26 supported questions. Reranking fixed the temporary-provider paraphrase but moved the release paraphrase to second place. All four missed the context-budget paraphrase in the first five results. With the hybrid generator and five hits, each mode produced exactly the labelled sources for 20/26 supported questions and refused 14/14 unsupported questions.

[Per-query rankings](../evals/search-decisions.csv) · [Full measurements](../evals/search-summary.json)

## Setup

Use the repository root and Python 3.12. The optional semantic extra includes the inference dependencies. The pinned exports are [MiniLM embeddings](https://huggingface.co/Xenova/all-MiniLM-L6-v2/tree/751bff37182d3f1213fa05d7196b954e230abad9) and [MS MARCO ranking](https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/tree/a09144355adeed5f58c8ed011d209bf8ee5a1fec).

```bash
python -m pip install -e '.[semantic,dev]'
models=$(mktemp -d)
mkdir "$models/embed" "$models/rank"
embed=https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9
rank=https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/resolve/a09144355adeed5f58c8ed011d209bf8ee5a1fec
for f in tokenizer.json onnx/model_quantized.onnx; do
  curl -fL "$embed/$f" -o "$models/embed/${f##*/}"
  curl -fL "$rank/$f" -o "$models/rank/${f##*/}"
done
(cd "$models" && sha256sum -c - <<'CHECKS'
da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0  embed/tokenizer.json
afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1  embed/model_quantized.onnx
d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66  rank/tokenizer.json
e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe  rank/model_quantized.onnx
CHECKS
) || exit 1
export RAG_EMBED_DIR="$models/embed" RAG_RANK_DIR="$models/rank"
RAG_SEARCH=dense python -m uvicorn app.main:app
```

Set `RAG_SEARCH=rerank` to apply the cross-encoder to the first 10 fused candidates (or more when top_k exceeds 10). Only that mode accepts an optional `RAG_MIN_LOGIT` threshold. Fusion combines positive ranks with a constant of 60. Dense and fusion modes need only the embedding files. The embedding model uses masked mean pooling, L2 normalization and a 256-token limit. The cross-encoder truncates query–passage pairs to 384 tokens. Long passages may lose information. All indexes are in memory, scan the corpus and disappear on restart. In the new modes each add operation replaces whole documents by ID.

## Reproduce

After following the [QA and dataset setup](semantic.md#reproduce-locally) in the same shell, run these commands. The second script measures the hybrid generator with each search backend.

```bash
python -m scripts.search_eval "$RAG_EMBED_DIR" "$RAG_RANK_DIR" "$work/dev.json" "$work/sample.json" > "$work/search.json"
python -m scripts.search_pipeline "$RAG_EMBED_DIR" "$RAG_RANK_DIR" "$work" > "$work/pipeline.json"
RAG_QA_MODEL_DIR="$work" python -m pytest -q
```
