# When related text cannot answer a question

The local generator refused all 14 unsupported questions in the repository fixtures. It refused **none of six** in a separate [Hugging Face SQuAD sample](https://github.com/huggingface/transformers/blob/b233c4fa4c70b86197961cd02ca3a71c734389ce/tests/fixtures/tests_samples/SQUAD/sample.json). This is a small external diagnostic, not a population estimate.

We supplied each question's original paragraph as one positive-scored hit. This bypasses retrieval so the experiment isolates the generator's refusal decision. A retained answer means the system returned text. The check does not score whether that text answers the question.

| Method | Supported cases retained | Unsupported cases declined |
| --- | --- | --- |
| Current extractive generator | 8/8 | 0/6 |
| Experimental sentence overlap | 3/8 | 3/6 |

The existing guard checks specific value types. For unfamiliar questions it often returns any positive-scored context. The experiment additionally requires a sentence matching at least half the normalized subject terms. This discards five supported examples while still missing three unsupported cases. Paraphrases may share few terms, and even perfect overlap can reverse a relationship. We kept this experiment out of the serving path.

The sample was inspected before developing the overlap variant, so it is no longer an untouched test set for that variant. Future changes need separate unseen data.

## Reproduce

From the repository root after installation, download the [pinned fixture](https://raw.githubusercontent.com/huggingface/transformers/b233c4fa4c70b86197961cd02ca3a71c734389ce/tests/fixtures/tests_samples/SQUAD/sample.json) as `sample.json` in a temporary directory. Pass its path to both commands.

```bash
python -m scripts.check_external /tmp/sample.json
python -m scripts.check_external /tmp/sample.json --overlap
```

The script expects the flat sample format with a data array and an answers.text list per question. An empty list denotes an unsupported question. The full nested SQuAD format requires conversion first. The report lists IDs and decision reasons without copying source paragraphs.
