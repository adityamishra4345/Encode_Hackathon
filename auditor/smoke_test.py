from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .checks import audit_creator, filter_posts_as_of
from .evaluate import evaluate_plan_constraints, run_benchmark


def main() -> None:
    as_of = "2026-10-01"
    posts = [
        {"post_id": "p1", "published_at": "2026-09-01T10:00:00Z", "views": 10000},
        {"post_id": "p2", "published_at": "2026-09-10T10:00:00Z", "views": 12000},
        {"post_id": "p3", "published_at": "2026-09-20T10:00:00Z", "views": 95000},
        {"post_id": "p_future", "published_at": "2026-10-15T10:00:00Z", "views": 999999},
    ]

    filtered = filter_posts_as_of(posts, as_of=as_of)
    assert [p["post_id"] for p in filtered] == ["p1", "p2", "p3"], "as_of leak detected"

    creator_report = audit_creator({"creator_id": "c_106"}, posts, as_of=as_of)
    assert "view_spike" in creator_report["flags"], "expected view_spike flag"

    sample_plan = {
        "brief": {
            "budget_inr": 1000000,
            "limits": {
                "min_creators": 2,
                "max_mega_creators": 1,
                "max_posts_per_creator": 3,
                "max_share_per_creator": 0.35,
            },
        },
        "spent_inr": 500000,
        "creators": [
            {"creator_id": "c1", "followers": 120000, "posts": 3, "amount_inr": 300000},
            {"creator_id": "c2", "followers": 80000, "posts": 2, "amount_inr": 200000},
        ],
    }
    assert evaluate_plan_constraints(sample_plan) == [], "unexpected constraint violations"

    fixture = {
        "creators": [{"creator_id": "c_106"}],
        "posts_by_creator": {"c_106": posts},
        "forecasts": [
            {"actual": 120000, "low": 90000, "mid": 130000, "high": 180000},
            {"actual": 250000, "low": 150000, "mid": 240000, "high": 320000},
        ],
    }

    with tempfile.TemporaryDirectory() as tmp:
        fixture_path = Path(tmp) / "bench.json"
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
        metrics = run_benchmark(fixture_path, as_of=as_of)
        assert metrics["trust_scores_finite"] is True
        assert metrics["creators_flagged"] == 1

    print("SMOKE_TEST_OK")


if __name__ == "__main__":
    main()
