"""Alternate two serving paths without changing the resilience workload."""
import json
import os
import subprocess
import sys
from statistics import mean


def summarize(reports):
    rows = []
    for clients in (10, 50, 100):
        for enabled in (False, True):
            samples = [s for run in reports if run["snapshots"] == enabled
                       for s in run["tenant"] if s["clients"] == clients]
            if len(samples) != 2 or any(
                s["attempted"] != 3 * clients or s["errors"] or
                s["verified"] != s["attempted"] or s["correct_top1"] != s["attempted"]
                or not s["restart_verified"] or s["persistent_counts"] != [50, 50]
                for s in samples
            ):
                raise RuntimeError("Incomplete or incorrect trial")
            rows.append(dict(clients=clients, snapshots=enabled,
                             mean_rps=round(mean(s["success_rps"] for s in samples), 2),
                             mean_p95_ms=round(mean(s["p95_ms"] for s in samples), 2)))
    return rows


if __name__ == "__main__":
    reports = []
    for enabled in (False, True, True, False):
        output = subprocess.check_output(
            [sys.executable, "-m", "scripts.resilience"],
            env=dict(os.environ, RAG_SMALL_INDEX_SNAPSHOTS=str(int(enabled)),
                     TOKENIZERS_PARALLELISM="false"))
        reports.append(dict(snapshots=enabled, **json.loads(output)))
    print(json.dumps(dict(summary=summarize(reports), runs=reports), indent=2))
