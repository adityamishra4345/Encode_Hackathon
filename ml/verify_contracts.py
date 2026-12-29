"""
Automated Contract, Anti-Leakage & Rule Audit for Member 1 (`ml/`).

Verifies every PS p.12/14/16 and Team Plan p.8-9 requirement:
1. Exact return columns for `topic_map`, `forecast`, `predict_creators`, `predict_posts`.
2. Strict future cutoff (`published_at >= as_of` ignored even with extreme fake values).
3. Strict 7-day snapshot lag (`(as_of - 7d, as_of)` view changes ignored in `predict_creators`).
4. Zero `post_id` caching (altered past views / titles immediately change outputs).
5. Zero `followers` / `price_per_post_inr` sensitivity.
6. Monotonic 80% ranges (`log_low <= log_mid <= log_high`) & finite values.
7. Determinism (two calls return identical outputs).
8. Minimal contract input schema works (missing optional `duration_second` / `is_short`).
9. Static scan confirming no `ml/*.py` reads `final_test` or `buffer_30d` data.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.influencer import predict_creators, predict_posts
from ml.topics.topic_mapper import topic_map
from ml.trend import forecast

POSTS_PATH = ROOT / "data" / "processed" / "posts.parquet"


def _load_sample_pretest(n_creators: int = 12) -> pd.DataFrame:
    df = pd.read_parquet(
        POSTS_PATH,
        columns=["post_id", "creator_id", "published_at", "title", "views", "collected_at",
                 "duration_second", "is_short", "split", "is_unseen"],
    )
    pre = df[(df["split"].isin(["train", "tuning"])) & (~df["is_unseen"])].copy()
    # Pick creators with plenty of history before 2026-09-04
    counts = pre.groupby("creator_id").size()
    chosen = counts[counts >= 60].sort_values(ascending=False).head(n_creators).index.tolist()
    sub = pre[pre["creator_id"].isin(chosen)].copy()
    return sub.drop(columns=["split", "is_unseen"]).reset_index(drop=True)


def check_static_no_test_reads() -> None:
    ml_dir = ROOT / "ml"
    flagged = []
    for p in list(ml_dir.glob("*.py")) + list((ml_dir / "topics").glob("*.py")):
        if p.name == "verify_contracts.py":
            continue
        text = p.read_text(encoding="utf-8")
        # Allow mentions in comments/docstrings/filters; flag actual file path reads
        for bad in ["final_test_seen.csv", "final_test_unseen.csv", "buffer_30d_seen.csv", "buffer_30d_unseen.csv"]:
            if bad in text:
                flagged.append((p.name, bad))
    assert not flagged, f"Found forbidden test file references: {flagged}"
    print("[PASS] 1. Static scan: zero final_test/buffer_30d CSV reads in ml/")


def check_topic_map(sample: pd.DataFrame) -> None:
    as_of = "2026-09-04"
    tiny = sample.head(40).copy()
    out1 = topic_map(tiny, as_of)
    out2 = topic_map(tiny, as_of)
    assert list(out1.columns) == ["post_id", "topic_id"], f"Bad topic_map cols: {list(out1.columns)}"
    assert out1.equals(out2), "topic_map not deterministic"

    # Cutoff test: append fake future post
    fut = tiny.iloc[[0]].copy()
    fut["post_id"] = "FUTURE_POST_999"
    fut["published_at"] = pd.Timestamp("2026-09-05 00:00:00", tz="UTC")
    fut["title"] = "iPhone 17 Pro Max Review Sunscreen Skincare BGMI Cricket"
    out_fut = topic_map(pd.concat([tiny, fut], ignore_index=True), as_of)
    assert "FUTURE_POST_999" not in set(out_fut["post_id"].astype(str)), "topic_map leaked future post!"
    assert out1.equals(out_fut), "topic_map changed when future row appended!"
    print("[PASS] 2. topic_map(posts, as_of): schema, determinism, future cutoff")


def check_predict_creators(sample: pd.DataFrame) -> None:
    as_of = "2026-09-04"
    expected_cols = ["creator_id", "usual_result", "log_low", "log_mid", "log_high", "history_posts"]
    out1 = predict_creators(sample, as_of)
    out2 = predict_creators(sample, as_of)
    assert list(out1.columns) == expected_cols, f"Bad predict_creators cols: {list(out1.columns)}"
    assert len(out1) > 0, "predict_creators returned empty!"
    pd.testing.assert_frame_equal(out1, out2)
    assert np.all(np.isfinite(out1[["usual_result", "log_low", "log_mid", "log_high"]].to_numpy()))
    assert np.all(out1["log_low"] <= out1["log_mid"])
    assert np.all(out1["log_mid"] <= out1["log_high"])
    assert np.all(out1["history_posts"] >= 10)

    # Future cutoff test: append extreme fake future posts (>= as_of)
    fut = sample.iloc[:5].copy()
    fut["post_id"] = [f"FUT_C_{i}" for i in range(5)]
    fut["published_at"] = pd.Timestamp("2026-09-04 00:00:00", tz="UTC")
    fut["views"] = 999_999_999
    out_fut = predict_creators(pd.concat([sample, fut], ignore_index=True), as_of)
    pd.testing.assert_frame_equal(out1, out_fut)

    # 7-day lag test: corrupt VIEWS inside (as_of - 7d, as_of) — MUST NOT change usual_result or predictions!
    lag_df = sample.copy()
    dt = pd.to_datetime(lag_df["published_at"], utc=True)
    lag_mask = (dt > pd.Timestamp("2026-08-28 00:00:00", tz="UTC")) & (dt < pd.Timestamp("2026-09-04 00:00:00", tz="UTC"))
    assert lag_mask.any(), "Need rows inside 7-day lag window for test"
    lag_df.loc[lag_mask, "views"] = 888_888_888
    out_lag = predict_creators(lag_df, as_of)
    pd.testing.assert_frame_equal(out1, out_lag)

    # Altered past data test (<= as_of - 7d): multiplying views by 5 MUST change usual_result!
    alt_df = sample.copy()
    dt_a = pd.to_datetime(alt_df["published_at"], utc=True)
    alt_df.loc[dt_a <= pd.Timestamp("2026-08-27 00:00:00", tz="UTC"), "views"] *= 5
    out_alt = predict_creators(alt_df, as_of)
    assert not np.allclose(out1["usual_result"].to_numpy(), out_alt["usual_result"].to_numpy()), \
        "predict_creators ignored altered past views (possible cache!)"

    # Forbidden feature test: adding extreme `followers` column MUST have zero effect!
    fol_df = sample.copy()
    fol_df["followers"] = 999_999_999
    fol_df["price_per_post_inr"] = 300_000
    pd.testing.assert_frame_equal(out1, predict_creators(fol_df, as_of))

    # Minimal contract schema test (only required p.8 columns, no duration_second/is_short)
    min_df = sample[["post_id", "creator_id", "published_at", "title", "views", "collected_at"]].copy()
    out_min = predict_creators(min_df, as_of)
    assert list(out_min.columns) == expected_cols and len(out_min) == len(out1)

    print(f"[PASS] 3. predict_creators(posts, as_of): schema, determinism, monotonicity, "
          f"future cutoff, 7-day lag, altered-data, zero followers, minimal schema ({len(out1)} creators)")


def check_predict_posts(sample: pd.DataFrame) -> None:
    as_of = "2026-09-04"
    expected_cols = ["post_id", "creator_id", "published_at", "usual_result", "log_low", "log_mid", "log_high", "history_posts"]
    tiny = sample[sample["creator_id"].isin(sample["creator_id"].unique()[:3])].copy()
    out1 = predict_posts(tiny, as_of)
    out2 = predict_posts(tiny, as_of)
    assert list(out1.columns) == expected_cols
    assert len(out1) > 0
    pd.testing.assert_frame_equal(out1, out2)
    assert np.all(out1["log_low"] <= out1["log_mid"])
    assert np.all(out1["log_mid"] <= out1["log_high"])
    assert (pd.to_datetime(out1["published_at"], utc=True) < pd.Timestamp(as_of, tz="UTC")).all()

    # Future cutoff test
    fut = tiny.iloc[[0]].copy()
    fut["post_id"] = "FUT_POST_X"
    fut["published_at"] = pd.Timestamp("2026-09-04 00:00:01", tz="UTC")
    fut["views"] = 999_999_999
    out_fut = predict_posts(pd.concat([tiny, fut], ignore_index=True), as_of)
    pd.testing.assert_frame_equal(out1, out_fut)

    # Altered title / views test
    alt = tiny.copy()
    alt["title"] = "BREAKING OFFICIAL TRAILER #shorts 2026!!!"
    out_alt = predict_posts(alt, as_of)
    assert not np.allclose(out1["log_mid"].to_numpy(), out_alt["log_mid"].to_numpy()), \
        "predict_posts ignored altered titles (possible cache!)"

    # Minimal contract schema test
    min_df = tiny[["post_id", "creator_id", "published_at", "title", "views", "collected_at"]].copy()
    out_min = predict_posts(min_df, as_of)
    assert list(out_min.columns) == expected_cols and len(out_min) == len(out1)

    print(f"[PASS] 4. predict_posts(posts, as_of): schema, determinism, monotonicity, "
          f"future cutoff, altered-title, minimal schema ({len(out1)} posts)")


def check_forecast(sample: pd.DataFrame) -> None:
    as_of = "2026-09-04"
    # Use a compact slice of posts from the last 100 days so topic_map runs quickly on GPU/CPU
    dt = pd.to_datetime(sample["published_at"], utc=True)
    sub = sample[dt >= pd.Timestamp("2026-05-01", tz="UTC")].copy().reset_index(drop=True)
    out1 = forecast(sub, as_of)
    out2 = forecast(sub, as_of)
    assert list(out1.columns) == ["topic_id", "label", "growth"], f"Bad forecast cols: {list(out1.columns)}"
    assert len(out1) > 0, "forecast returned empty!"
    pd.testing.assert_frame_equal(out1, out2)
    assert np.all(np.isfinite(out1["growth"].to_numpy()))
    assert np.all(out1["growth"].to_numpy() > 0)
    assert out1["growth"].is_monotonic_decreasing

    # Future cutoff test: inject 25 fake future posts (>= as_of) on one topic
    fut_rows = []
    for i in range(25):
        r = sub.iloc[0].to_dict()
        r["post_id"] = f"FUT_TREND_{i}"
        r["published_at"] = pd.Timestamp("2026-09-05 12:00:00", tz="UTC")
        r["title"] = "iPhone 17 Pro Max Review Apple Comparison"
        fut_rows.append(r)
    out_fut = forecast(pd.concat([sub, pd.DataFrame(fut_rows)], ignore_index=True), as_of)
    pd.testing.assert_frame_equal(out1, out_fut)

    # Altered title test: rewrite 30 recent titles to a single topic -> growth MUST change!
    alt = sub.copy()
    dt_a = pd.to_datetime(alt["published_at"], utc=True)
    rec_idx = alt.index[dt_a >= pd.Timestamp("2026-08-20", tz="UTC")][:40]
    alt.loc[rec_idx, "title"] = "Best Sunscreen SPF 50 Skincare Routine for Glowing Skin"
    out_alt = forecast(alt, as_of)
    changed = (len(out1) != len(out_alt)) or (not np.allclose(
        out1.sort_values("topic_id")["growth"].to_numpy() if len(out1) == len(out_alt) else [0.0],
        out_alt.sort_values("topic_id")["growth"].to_numpy() if len(out1) == len(out_alt) else [1.0],
    ))
    assert changed, "forecast ignored altered titles (possible precomputed cache!)"

    print(f"[PASS] 5. forecast(posts, as_of): schema, determinism, sorted growth, "
          f"future cutoff, dynamic altered-data ({len(out1)} active topics)")


def main():
    print("=== Member 1 Contract & Anti-Leakage Audit ===")
    check_static_no_test_reads()
    sample = _load_sample_pretest(n_creators=12)
    check_topic_map(sample)
    check_predict_creators(sample)
    check_predict_posts(sample)
    check_forecast(sample)
    print("\nALL 5 AUDIT SUITES PASSED!")


if __name__ == "__main__":
    main()
