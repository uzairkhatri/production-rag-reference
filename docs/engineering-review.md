# Engineering review

Reviewed the feature branch starting at `14c927f`. This was an implementation review and local regression pass. It does not establish production readiness or constitute independent sign-off.

## Reproduced and corrected

| Reproduction | Change |
| --- | --- |
| Replace a 300-word document with one word in the default index. Two old chunks remained searchable. | Replace the entire document under a lock and search a consistent snapshot. |
| Submit a whitespace-only update. The default endpoint could report success with zero chunks. | Reject blank fields and questions during validation, preserving the previous document. |
| Limit model context to two words and inspect the returned citation. It included excluded words. | Build previews and token-overlap checks from the selected evidence. |
| Extract an answer beyond the first 240 characters. The preview showed only the beginning of the passage. | Use the selected span for semantic citations. Previews remain capped at 240 characters. |
| Run the pytest console command after a non-editable wheel installation outside the source tree. Seven test modules failed to import project scripts. | Include the repository root in the pytest import path when testing from the checkout. |

## Verification

A fresh Python 3.12 environment passed the dependency check. Both pytest entry points passed 167 tests with local models configured. Without the model directories, 162 passed and five optional integrations skipped. The installed Starlette test client emitted a deprecation warning about its HTTP client dependency.

The tests in [test_published_results.py](../tests/test_published_results.py) recompute generator counts, ranking metrics and gate decisions from saved per-question rows. The two 1,000-question samples and the 120 external search questions have disjoint IDs. This checks consistency of the recorded results. It does not independently relabel examples or rerun every external inference.

Both offline regression suites passed with `--min-abstention 1`. Running [search_pipeline.py](../scripts/search_pipeline.py) again with local models reproduced 20/26 exact source sets and 14/14 unsupported refusals across each of the four search modes. Six answerable questions still receive no answer in hybrid mode.

The restart test verified 500 responses and 500 unique trace IDs with 16 clients. Median latency was 24.6 ms and p95 was 34.8 ms on loopback with two short documents. See the [tenant test scope](tenant.md#verification).

## Remaining release checks

- Run the Compose service on a Docker host and verify file permissions, volume persistence and restart behavior. Only configuration parsing has been verified.
- Test with representative tenant sizes, document lengths and query diversity. The two-document workload cannot support a capacity claim.
- Validate request limits, rate controls, monitoring and recovery for the intended deployment. The reference app is single-worker.
- Obtain a separate reviewer’s assessment before making production claims. Hosted CI and Python versions other than 3.12 were outside this local pass.
