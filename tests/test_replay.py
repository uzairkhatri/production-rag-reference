import json
from scripts.replay import render


def test_replay_preserves_both_suites_and_exposes_retrieval_failures():
    rows = json.JSONDecoder().raw_decode(render().split("const rows=", 1)[1])[0]
    assert len(rows) == 40
    assert all(row["source"] and row["answer_excerpt"] for row in rows)
    assert any(row["failures"] for row in rows)
    assert any(row["abstained"] for row in rows)
    assert any(not row["abstained"] for row in rows)
