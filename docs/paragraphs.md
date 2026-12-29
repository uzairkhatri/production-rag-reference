# Can better ranking prevent unsupported excerpts?

On 150 paired passages BM25 put 11 more labelled passages first than the local retriever. Both methods returned excerpts for 142 of 150 questions labelled unanswerable. Ranking alone did little to help the generator decline.

| Method | First | Top five | Returned text on supported | Reference span in cited source | Refused unsupported |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default search and reranking | 125 | 141 | 142 | 123 | 8 |
| BM25 | 136 | 145 | 142 | 134 | 8 |
| BM25 with experimental overlap filter | 73 | 73 | 74 | 72 | 89 |

Each column has 150 opportunities. First and top five count the original source among supported questions. Span counts require a case-sensitive reference substring in the returned excerpt from that source after whitespace normalization. Copying the whole paragraph can pass. These are evidence inclusion counts, not answer accuracy. The negative label applies to the original passage. Another passage could contain a valid answer.

## Try the alternative

Set `RAG_SEARCH=bm25` before starting the demo API. The in-memory index uses k1 1.2 and b 0.75, scores unique query terms and rebuilds on writes. Use it for small collections. The default remains local. The optional tenant API has its own search implementation.

The experimental filter keeps only top-five candidates matching at least three quarters of the normalized question terms. It lost 68 supported responses compared with BM25. It stays in the evaluation script. No model or external API is required.

## Sample and limits

[Stanford SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) by Rajpurkar and colleagues, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), supplies Wikipedia passages, questions, answer spans and negative labels. [Per-question results](../evals/paragraphs.csv) contain identifiers and measured outcomes.

The earlier studies left only seven eligible paired passages in the development set. This diagnostic samples the **training split**, excluding development passage texts and known question IDs from earlier checks. No model was trained here. Seed 781 selects 150 distinct paragraphs of at most 240 words with both labels and one random question per label. All 150 paragraphs compete in the same index. Each method uses five candidates and the same 240-word local excerpt generator. The experiment bypasses API chunking and request-level budget trimming.

The filter was explored after inspecting aggregate results. This sample is unsuitable for blind model evaluation or estimating performance on customer data. Recheck on a separate corpus before changing the default.

## Reproduce with Python 3.12

After installing the project, print the stored results with `python -m scripts.paragraph_summary`. To repeat the complete comparison from the repository root, run

```bash
work=$(mktemp -d)
base=https://rajpurkar.github.io/SQuAD-explorer/dataset
curl -fsSL "$base/train-v2.0.json" -o "$work/train.json"
curl -fsSL "$base/dev-v2.0.json" -o "$work/v2.json"
curl -fsSL https://raw.githubusercontent.com/huggingface/transformers/b233c4fa4c70b86197961cd02ca3a71c734389ce/tests/fixtures/tests_samples/SQUAD/sample.json -o "$work/sample.json"
python -m scripts.paragraph_eval "$work" > "$work/repeat.csv"
diff evals/paragraphs.csv "$work/repeat.csv"
```

The runner verifies the three downloads by SHA-256. The development data and the small Hugging Face fixture are used for exclusions only.
