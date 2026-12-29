# When to return no answer

On 100 fresh unsupported questions, switching from local excerpts to the existing semantic reader prevented 82 responses. A minimum answer margin of 2 prevented two more, at the cost of one exact answer on the supported side.

| BM25 and generator | Refused unsupported / 100 | Answered supported / 100 | Exact answer and right source / 100 |
| --- | ---: | ---: | ---: |
| Local excerpts | 4 | 91 | Unscored |
| Semantic, default margin 0 | 86 | 88 | 72 |
| Semantic, margin 2 | 88 | 86 | 71 |

Twelve unsupported cases still got answers. Of 86 supported responses, 15 missed the exact answer or source criterion. A valid paraphrase can miss exact match. These are factual reading questions. Recheck on your own documents before selecting a threshold, especially for procedural questions.

## Use the local QA model

Follow the [pinned model download and verification steps](semantic.md#reproduce-locally) through the checksum check. With the model files in the same shell's `$work` directory, run

```bash
export RAG_SEARCH=bm25
export RAG_GENERATOR_PROVIDER=semantic
export RAG_QA_MODEL_DIR="$work"
export RAG_MIN_QA_MARGIN=2
python -m uvicorn app.main:app --host 127.0.0.1
```

The margin is the best span score minus the null score. A tie or lower score returns no citations. This value is model-specific and is not a probability. An unset threshold keeps the existing behavior. It also applies to factual QA within hybrid mode. Local excerpts and hybrid procedural routing bypass this check. The demo API chunks documents and uses different defaults for context and candidate counts, so API results may vary.

## Reproduce

Run `python -m scripts.refusal_eval "$work" > repeat.csv` using the model and both JSON downloads from the linked instructions. The runner checks file digests and disables ONNX Runtime telemetry. Compare with [per-question decisions](../evals/refusal.csv). Floating point margins may vary by runtime.

The runner uses SQuAD 2.0 development data and removes question IDs found in the prior semantic, hybrid, search, paragraph and small sample checks. Some passages have appeared before. Seed 4187 selects 150 distinct paragraphs up to 240 words, with one question of each label per paragraph. All 150 passages compete in BM25. The generator sees up to five hits within 240 words. Labels apply to the original passage, so another passage could answer a negative question.

The first 50 pairs select an integer threshold from 0 through 20. Maximize correct sourced answers plus correct refusals while keeping at least 90% of the original correct sourced answers. Ties prefer more exact answers, then the smaller threshold. Calibration retained 36 of 36 correct sourced answers and moved from 43 to 44 correct refusals. The other 100 pairs produced the table above. No model training took place.

In the CSV, `negative` is the question label, `local` records excerpt delivery, and a positive `margin` means the unfiltered model answered. `exact` requires both SQuAD-normalized answer equality and the labelled source before filtering. Multiply by `accepted` to score filtered answers. The runner verifies filtered test decisions against a second model pass. These results use a different split from the earlier 300-question training diagnostic.

Data from [Stanford SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar and colleagues, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
