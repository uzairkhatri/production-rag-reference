# Hybrid answers

Choose hybrid mode when users ask for instructions as well as short facts. It runs locally and requires the same model files as semantic mode. The default generator remains unchanged.

## Run

Complete the [local model and dataset setup](semantic.md#reproduce-locally). From the repository root in the same shell, start the API with these environment variables.

```bash
RAG_GENERATOR_PROVIDER=hybrid RAG_QA_MODEL_DIR="$work" python -m uvicorn app.main:app
```

Ingest your documents through `POST /documents`, then send a question to `POST /query`. For a local demonstration with the bundled runbooks, run the benchmark below instead. No API server is needed for evaluation.

## Routing and limits

- Short factual questions use the local QA model. A model refusal stays a refusal.
- English procedural phrases trigger a search for one or two source sentences containing an instruction and overlapping subject terms. Matching is lexical and can miss paraphrases or accept a nearby but unrelated instruction.
- Recognized compound questions split at explicit question clauses or paired passive verbs. Each part uses the same ranked candidates and shared word window. Numbered references correspond to the returned citation order. Failure to support any recognized part suppresses the whole answer and all citations.
- The system combines source excerpts. It cannot reconcile contradictions or perform unrestricted multi-hop inference. Unrecognized compound forms can receive partial answers. More than three recognized parts trigger refusal.

## Engineering results

With top-five retrieval over the two existing suites, the label check compares the set of cited document IDs with all required IDs. Extra sources count as mismatches. A match does not verify individual claims.

| Result | Default | Semantic | Hybrid |
| --- | ---: | ---: | ---: |
| Supported questions receiving text | 26/26 | 12/26 | 20/26 |
| Exactly the required sources | 6/26 | 9/26 | 20/26 |
| Both required sources with no extras | 0/2 | 0/2 | 2/2 |
| Unsupported questions refused | 14/14 | 14/14 | 14/14 |

These are development fixtures. We used them to refine routing. The two compound examples cover citation metadata with permission checks, and retry handling with incident tracing. Removing each required document in turn caused four refusals with no citations. Tests also check for key phrases in the complete answers. Two cases are too few to establish general multi-document reliability.

## Fresh factual comparison

The second draw includes 1,000 questions from 440 SQuAD 2.0 development paragraphs. It excludes the earlier 14-question sample and all paragraphs associated with the first 1,000 IDs, including normalized duplicates. Both model modes use the same weights and the same passages. Each question receives its original paragraph as a positive hit. This isolates generation and does not measure retrieval.

| Measure | Default | Semantic | Hybrid |
| --- | ---: | ---: | ---: |
| Unsupported questions refused | 36/500 | 408/500 | 412/500 |
| Supported questions receiving text | 476/500 | 449/500 | 441/500 |
| Normalized exact matches on supported questions | 0/500 | 395/500 | 386/500 |
| Mean token F1 on supported questions | 6.42% | 83.81% | 81.94% |
| Median generation time | 0.016 ms | 36.3 ms | 37.0 ms |
| 95th percentile generation time | 0.096 ms | 68.9 ms | 70.9 ms |

Only 18 examples triggered a procedural phrase. After adjusting excerpt boundaries to retain a preceding definition, we reran those 18 and verified identical decisions and scores. Timing is from the original sequential CPU run, excluding model loading and retrieval. There were no paid model calls. Infrastructure costs were not measured.

Short-answer metrics penalize excerpts. The small difference in refusals between the two model modes does not establish a reliable advantage. Hybrid still answered 88 unsupported questions. Keep semantic mode for focused fact extraction and evaluate hybrid on your own labelled procedures before use.

## Reproduce

```bash
python -m scripts.hybrid_eval "$work/dev.json" "$work/sample.json" "$work" > "$work/hybrid.json"
RAG_QA_MODEL_DIR="$work" python -m pytest -q
```

The JSON contains runbook answers, source IDs, external decisions, per-case scores and timings. The [compact decision table](../evals/hybrid-decisions.csv) contains no external paragraphs. The existing regression workflow still checks the default generator.
