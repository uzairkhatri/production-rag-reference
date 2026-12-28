# Local answer extraction and refusal

Use the optional semantic generator for questions with short answers in a single passage. It picks a span from the source or declines. It cannot combine instructions across documents or independently confirm that a statement is true.

## Paired benchmark

We tested both generators on the same 1,000 questions across 690 paragraphs from the SQuAD 2.0 development split. Each question received its original paragraph as a positive hit. This isolates generation from retrieval. The sample contains 500 questions of each class, so its class proportions need not match a deployed workload.

| Measure | Default excerpt generator | TinyRoBERTa QA |
| --- | ---: | ---: |
| Unsupported questions refused | 29/500 (5.8%) | 407/500 (81.4%) |
| Unsupported questions answered | 471 | 93 |
| Answerable questions refused | 27 | 45 |
| Answerable questions receiving a response | 473 | 455 |
| Normalized exact matches on 500 answerable questions | 0 | 395 |
| Mean token F1 on those questions | 6.15% | 84.85% |
| Median time per generation | 0.017 ms | 37.2 ms |
| 95th percentile time | 0.095 ms | 78.3 ms |

Exact match and token F1 favor short answers over the default full excerpts. A refusal on a supported question scores zero. The reference match uses the best normalized human answer. The model still returned text on 93 unsupported questions. [Per-question decisions](../evals/semantic-decisions.csv) omit source passages and model weights.

Timing covers one sequential CPU run, including tokenization and span selection, excluding model loading, retrieval, network and API overhead. The runtime used two intra-op threads. Both generators made zero paid inference requests. CPU, memory and hosting costs depend on the deployment. No dollar estimate for those resources was measured.

## What changed with retrieval

On the repository's 40 questions using top-five retrieval, both generators refused all 14 unsupported questions. The default returned excerpts for 26/26 supported cases. The model returned spans for 12/26, missing many paraphrases and procedural questions. Returning a span does not prove completeness. A question requiring multiple sources may get only part of an answer.

The default stays unchanged. The optional generator replaces the value-pattern checks for that mode. It compares each context span's start and end score with the null score at token zero, returning only the winning source if the margin is positive. The margin is not a calibrated probability. Inputs use 384-token windows with 64-token overlap, at most 30 answer tokens and the existing context word budget. Questions over 128 encoded tokens or 2,048 UTF-8 bytes and individual passages over 32 KiB trigger a refusal.

## Reproduce locally

Run from the repository root using Python 3.12. The benchmark used ONNX Runtime 1.32.0, tokenizers 0.22.2 and NumPy 2.3.5. The model is the [quantized TinyRoBERTa SQuAD2 export](https://huggingface.co/onnx-community/tinyroberta-squad2-ONNX/tree/7c9f69b7e6228375169a4553bcfa6639152e3a69). Use a fresh working directory for model and dataset downloads.

```bash
python -m pip install -e '.[semantic,dev]'
work=$(mktemp -d)
model=https://huggingface.co/onnx-community/tinyroberta-squad2-ONNX/resolve/7c9f69b7e6228375169a4553bcfa6639152e3a69
curl -fL "$model/tokenizer.json" -o "$work/tokenizer.json"
curl -fL "$model/onnx/model_quantized.onnx" -o "$work/model_quantized.onnx"
curl -fL https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json -o "$work/dev.json"
curl -fL https://raw.githubusercontent.com/huggingface/transformers/b233c4fa4c70b86197961cd02ca3a71c734389ce/tests/fixtures/tests_samples/SQUAD/sample.json -o "$work/sample.json"
(cd "$work" && sha256sum -c - <<'CHECKS'
4db70e7a019e32bf652fb9d30a5c24d18b6949fae2f1dd00d9fe6d43052b77cd  model_quantized.onnx
7b62d797c95d1563d3467f48daad0eca3e150f2d587e7e687b557c9ef1b25473  tokenizer.json
80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8  dev.json
17cdda9be5d18972d2834776734355ff7af3723086fd13c065183a05dbed46ba  sample.json
CHECKS
) || exit 1
python -m scripts.semantic_eval "$work/dev.json" "$work/sample.json" "$work" > "$work/results.json"
python -m scripts.check_runbooks "$work" > "$work/runbooks.json"
RAG_QA_MODEL_DIR="$work" python -m pytest -q
```

The sampler excludes previous paragraph text and paragraphs sharing any previous question ID, then draws 500 per class with seed 42. The model was fine-tuned for this benchmark family. Treat these results as an in-domain diagnostic. No independent domain validation or production reliability guarantee follows from it.

To run the API after setup, use the same shell.

```bash
RAG_GENERATOR_PROVIDER=semantic RAG_QA_MODEL_DIR="$work" python -m uvicorn app.main:app
```

The model loads from local files only. Omit both environment variables to return to the default. The existing regression gate continues to exercise the default generator.
