# Reducing tenant search lock contention

At 32 direct search workers the original implementation spent an average 82.2 ms waiting for the store lock out of 93.2 ms total. With warm snapshots, average lock wait fell to 0.002 ms and total search time to 17.3 ms. Embedding accounted for 16.6 ms of the remaining work. The [stage measurements](../evals/tenant-profile.json) cover 200 direct searches per condition and exclude HTTP queueing.

## Compare the same HTTP workload

| Clients | Original requests/s | Snapshot requests/s | Original p95 ms | Snapshot p95 ms |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 164.50 | 301.22 | 69.67 | 40.08 |
| 50 | 143.02 | 266.11 | 374.16 | 204.69 |
| 100 | 173.31 | 298.59 | 620.51 | 335.61 |

Each cell averages two runs, including the two per-run p95 values. Run order was off, on, on, off. All 1,920 timed requests returned the expected tenant and document. At 100 clients the original p95 ranged from 493 to 748 ms and the snapshot p95 from 321 to 350 ms. The original [resilience report](resilience.md) used a different session. Compare within this experiment. Two runs per setting give limited evidence about variability.

The [raw results](../evals/snapshot-comparison.json) include every comparison trial. Each trial restarts the API before measuring three waves per client count. Two warm-up probes populate the snapshots. Each tenant has 50 documents. Questions repeat synthetic titles and admission limits are raised. This measures warm reads on a small index. It excludes snapshot construction time, sustained writes and larger collections. The provider simulation runs separately.

## Enable for a single worker

Set `RAG_SMALL_INDEX_SNAPSHOTS=1` before starting the [tenant API](tenant.md) or Compose. Leave unset for the original path. Qdrant remains the persistent store. On the first read under the store lock, the API loads up to 128 single-chunk documents for the authenticated tenant. It keeps at most four recently accessed tenant entries, including fallback markers. Multi-chunk, empty and larger collections use the existing Qdrant search. A write invalidates that tenant's entry under the same lock before upsert.

Each query still runs the encoder. Readers score immutable stored vectors outside the store lock and sort positive hits by descending score and chunk ID. A concurrent reader can finish using the version it acquired before a replacement. Reads starting after the write completes see the replacement. Ties at the top-K boundary can differ from Qdrant's selection. This optimization trades memory and cold-read latency for less lock contention. Large payloads and frequent replacements can make it unsuitable. Only writes through this process participate in invalidation.

## Repeat

Follow the [model setup](resilience.md#reproduce) with Python 3.12. Run separately on an idle host.

```bash
TOKENIZERS_PARALLELISM=false python -m scripts.profile_tenant > stages.json
python -m scripts.compare_snapshots > comparison.json
```

The comparison stops on HTTP errors, count mismatches or incorrect first results. The profile times lock acquisition directly with an instrumented lock. It uses one and 32 threads and a warm index.
