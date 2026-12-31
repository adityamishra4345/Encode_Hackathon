from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

from .checks import audit, audit_creator, filter_posts_as_of, fit
from .evaluate import evaluate_plan_constraints, run_benchmark


def main() -> None:
    as_of = "2026-10-01"
    posts = [
        {"post_id": "p1", "creator_id": "c_106", "published_at": "2026-09-01T10:00:00Z", "views": 10000, "title": "skincare routine morning"},
        {"post_id": "p2", "creator_id": "c_106", "published_at": "2026-09-10T10:00:00Z", "views": 12000, "title": "daily sunscreen review"},
        {"post_id": "p3", "creator_id": "c_106", "published_at": "2026-09-20T10:00:00Z", "views": 95000, "title": "spf glow beauty tips"},
        {"post_id": "p_future", "creator_id": "c_106", "published_at": "2026-10-15T10:00:00Z", "views": 999999, "title": "future post"},
        {"post_id": "p_nan", "creator_id": "c_106", "published_at": "2026-09-28T10:00:00Z", "views": float("nan"), "title": "masked recent post"},
    ]

    filtered = filter_posts_as_of(posts, as_of=as_of)
    assert [p["post_id"] for p in filtered] == ["p1", "p2", "p3", "p_nan"], "as_of leak detected"

    creator_report = audit_creator({"creator_id": "c_106"}, posts, as_of=as_of)
    assert "view_spike" in creator_report["flags"], "expected view_spike flag"
    assert isinstance(creator_report["evidence"], list) and len(creator_report["evidence"]) >= 1

    # Bridge contract check: audit(posts, as_of)
    audit_rows = audit(posts, as_of=as_of)
    assert isinstance(audit_rows, list) and len(audit_rows) == 1
    row = audit_rows[0]
    assert set(row.keys()) == {"creator_id", "trust", "flags", "evidence"}
    assert math.isfinite(row["trust"]) and 0.0 <= row["trust"] <= 1.0
    assert all(e.get("type") == "post" and "id" in e and "note" in e for e in row["evidence"])

    # Regression 1: single-snapshot collected_at > as_of retains older views & flags spike
    single_snap = [
        {
            "post_id": f"ss_{i}",
            "creator_id": "c_snap",
            "published_at": f"2026-09-{1 + i:02d}T10:00:00Z",
            "collected_at": "2026-12-26T00:00:00Z",
            "views": 1000 if i < 15 else 8000,
            "title": "skincare vlog",
        }
        for i in range(25)
    ]
    ss_res = audit(single_snap, as_of="2026-10-02")[0]
    assert "view_spike" in ss_res["flags"], f"single-snapshot spike dropped: {ss_res}"
    assert "insufficient_history" not in ss_res["flags"], f"unexpected insufficient_history: {ss_res}"
    assert "no_matured_views" not in ss_res["flags"], f"unexpected no_matured_views: {ss_res}"

    # Regression 2: multi-snapshot collected_at >= as_of still masks future-collected views
    multi_snap = [
        {
            "post_id": f"ms_{i}",
            "creator_id": "c_multi",
            "published_at": f"2026-09-{1 + i:02d}T10:00:00Z",
            "collected_at": ("2026-09-20T00:00:00Z" if i < 12 else "2026-10-10T00:00:00Z"),
            "views": 1000 if i < 12 else 50000,
            "title": "skincare vlog",
        }
        for i in range(20)
    ]
    ms_res = audit(multi_snap, as_of="2026-10-02")[0]
    assert "view_spike" not in ms_res["flags"], f"multi-snapshot future collected_at leaked: {ms_res}"

    # Regression 3: unmasked inflated views inside (as_of - 7d, as_of) must not affect output
    lag_base = [
        {
            "post_id": f"lg_{i}",
            "creator_id": "c_lag",
            "published_at": f"2026-09-{1 + i:02d}T10:00:00Z",
            "views": 2000,
            "title": "daily skincare",
        }
        for i in range(20)
    ]
    lag_inflated = list(lag_base) + [
        {
            "post_id": "lg_hot",
            "creator_id": "c_lag",
            "published_at": "2026-09-28T10:00:00Z",
            "views": 9999999,
            "title": "daily skincare",
        }
    ]
    lag_clean_res = audit(lag_base + [{"post_id": "lg_hot", "creator_id": "c_lag", "published_at": "2026-09-28T10:00:00Z", "views": 2000, "title": "daily skincare"}], as_of="2026-10-02")[0]
    lag_hot_res = audit(lag_inflated, as_of="2026-10-02")[0]
    assert lag_clean_res == lag_hot_res, f"7d view lag leaked: {lag_clean_res} vs {lag_hot_res}"
    assert all(ev["id"] != "lg_hot" for ev in lag_hot_res["evidence"]), "view evidence inside 7d lag window"

    # Regression 4: posts at ts == as_of and ts > as_of are strictly excluded
    boundary_added = list(single_snap) + [
        {"post_id": "at_cutoff", "creator_id": "c_snap", "published_at": "2026-10-02T00:00:00Z", "collected_at": "2026-12-26T00:00:00Z", "views": 99999999, "title": "unrelated crypto pump"},
        {"post_id": "after_cutoff", "creator_id": "c_snap", "published_at": "2026-10-05T10:00:00Z", "collected_at": "2026-12-26T00:00:00Z", "views": 99999999, "title": "unrelated crypto pump"},
    ]
    assert audit(boundary_added, as_of="2026-10-02")[0] == ss_res, "cutoff boundary leak detected"

    # Regression 5: batch independence + determinism
    outlier = [
        {"post_id": f"out_{i}", "creator_id": "c_outlier", "published_at": f"2026-09-{1 + i:02d}T10:00:00Z", "collected_at": "2026-12-26T00:00:00Z", "views": 500 if i < 12 else 500000, "title": "tech news"}
        for i in range(25)
    ]
    batch_map = {r["creator_id"]: r for r in audit(single_snap + outlier, as_of="2026-10-02")}
    assert batch_map["c_snap"] == ss_res, f"batch coupling detected: {batch_map['c_snap']} vs {ss_res}"
    assert audit(single_snap, as_of="2026-10-02") == [ss_res], "non-deterministic audit output"

    # Regression 6: all-masked views vs all-0.0 views
    all_masked = [
        {"post_id": f"am_{i}", "creator_id": "c_masked", "published_at": f"2026-09-{26 + i:02d}T10:00:00Z", "views": 5000, "title": "vlog"}
        for i in range(5)
    ]
    am_res = audit(all_masked, as_of="2026-10-02")[0]
    assert "no_matured_views" in am_res["flags"] and math.isfinite(am_res["trust"]) and 0.0 <= am_res["trust"] <= 1.0

    all_zero = [
        {"post_id": f"az_{i}", "creator_id": "c_zero", "published_at": f"2026-09-{1 + i:02d}T10:00:00Z", "views": 0.0, "title": "vlog"}
        for i in range(12)
    ]
    az_res = audit(all_zero, as_of="2026-10-02")[0]
    assert math.isfinite(az_res["trust"]) and 0.0 <= az_res["trust"] <= 1.0

    # Bridge contract check: fit(posts, brief, as_of)
    brief = {"topics": ["skincare", "beauty"], "avoid": ["medical claims"]}
    fit_rows = fit(posts, brief=brief, as_of=as_of)
    assert isinstance(fit_rows, list) and len(fit_rows) == 1
    frow = fit_rows[0]
    assert set(frow.keys()) == {"creator_id", "fits", "reason"}
    assert isinstance(frow["fits"], bool) and isinstance(frow["reason"], str) and frow["reason"]

    # Avoid-list rejection check
    bad_posts = [
        {"post_id": "b1", "creator_id": "c_bad", "published_at": "2026-09-10T10:00:00Z", "views": 5000, "title": "miracle medical claims cure cancer"},
        {"post_id": "b2", "creator_id": "c_bad", "published_at": "2026-09-15T10:00:00Z", "views": 5000, "title": "medical claims doctor approved cure"},
    ]
    bad_fit = fit(bad_posts, brief=brief, as_of=as_of)
    assert bad_fit[0]["fits"] is False, "expected avoid-list rejection"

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
