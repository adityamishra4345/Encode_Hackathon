"""
Trend Scout v1 (`ml/trend.py`) — Member 1 contract-ready module.

Backend contract (Team Plan p. 8-9):
    forecast(posts, as_of) -> DataFrame(['topic_id', 'label', 'growth'])

Guarantees:
- Strictly ignores every post with `published_at >= as_of` (no future leakage).
- Calls `ml.topics.topic_mapper.topic_map(posts, as_of)` dynamically on whatever
  `posts` table is passed in (never reuses precomputed counts on altered data).
- Loads frozen Ridge + LightGBM models from `ml/artifacts/trend_model.joblib`
  (trained strictly on `train_seen <= 2026-07-10`).
- Local training / tuning (`python ml/trend.py`) uses `topic_counts_pretest.parquet`
  and writes `ml/artifacts/trend_model.joblib`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
COUNTS = ROOT / "data" / "processed" / "topic_counts_pretest.parquet"
TOPICS_CSV = ROOT / "ml" / "topics" / "topics.csv"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "trend_model.joblib"

# 5 weekly tuning forecast dates (2026-09-04 + 27 days = 2026-10-01, exact end of tuning)
TUNE_DATES = ["2026-08-07", "2026-08-14", "2026-08-21", "2026-08-28", "2026-09-04"]

# Latest train date whose next_4w answer key ends strictly before tuning (2026-08-06)
TRAIN_END = pd.Timestamp("2026-07-10")

FEATURES = [
    "log_last_4w", "log_momentum", "log_vs_12w", "log_vs_24w", "log_vs_52w",
    "log_1w_vs_4w", "log_2w_vs_4w", "log_creator_mom", "creator_vs_12w",
    "posts_per_creator_day", "yoy_log_growth", "zscore_24w", "cv_24w",
    "sin_doy", "cos_doy",
]


def _load_topic_labels() -> dict[str, str]:
    df = pd.read_csv(TOPICS_CSV, usecols=["topic_id", "label"])
    return dict(zip(df["topic_id"].astype(str), df["label"].astype(str)))


def load_daily_grids(path: Path = COUNTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return dense (date x topic_id) grids for daily posts and daily active creator counts."""
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    posts = df.pivot_table(index="date", columns="topic_id", values="posts", aggfunc="sum", fill_value=0)
    creators = df.pivot_table(index="date", columns="topic_id", values="creators", aggfunc="sum", fill_value=0)
    full_days = pd.date_range(posts.index.min(), posts.index.max(), freq="D")
    return posts.reindex(full_days, fill_value=0), creators.reindex(full_days, fill_value=0)


def window_sum(grid: pd.DataFrame, start: pd.Timestamp, days: int) -> np.ndarray:
    """Sum values over [start, start + days - 1] inclusive."""
    end = start + pd.Timedelta(days=days - 1)
    if grid.empty or start > grid.index.max() or end < grid.index.min():
        return np.zeros(grid.shape[1], dtype=np.float32)
    return grid.loc[start:end].sum(axis=0).to_numpy(dtype=np.float32)


def make_snapshot(
    posts: pd.DataFrame, creators: pd.DataFrame, as_of: str, with_target: bool = True
) -> pd.DataFrame:
    """Build strictly past-only features for one forecast date (+ true growth if requested)."""
    d = pd.Timestamp(as_of).tz_localize(None).normalize()
    min_day = posts.index.min()

    last_1w = window_sum(posts, d - pd.Timedelta(days=7), 7)
    last_2w = window_sum(posts, d - pd.Timedelta(days=14), 14)
    last_4w = window_sum(posts, d - pd.Timedelta(days=28), 28)       # [d-28, d-1]
    prev_4w = window_sum(posts, d - pd.Timedelta(days=56), 28)       # [d-56, d-29]
    last_12w = window_sum(posts, d - pd.Timedelta(days=84), 84) / 3.0
    last_24w = window_sum(posts, d - pd.Timedelta(days=168), 168) / 6.0

    avail_52 = min(364, max(28, (d - min_day).days))
    last_52w = window_sum(posts, d - pd.Timedelta(days=avail_52), avail_52) / (avail_52 / 28.0)

    blocks_24w = np.stack(
        [window_sum(posts, d - pd.Timedelta(days=28 * (k + 1)), 28) for k in range(6)],
        axis=0,
    )
    mean_24w = blocks_24w.mean(axis=0)
    std_24w = blocks_24w.std(axis=0)

    c_last_4w = window_sum(creators, d - pd.Timedelta(days=28), 28)
    c_prev_4w = window_sum(creators, d - pd.Timedelta(days=56), 28)
    c_last_12w = window_sum(creators, d - pd.Timedelta(days=84), 84) / 3.0

    yoy_prev_start = d - pd.Timedelta(days=393)
    if yoy_prev_start >= min_day:
        yoy_last_4w = window_sum(posts, yoy_prev_start, 28)
        yoy_next_4w = window_sum(posts, d - pd.Timedelta(days=365), 28)
        yoy_growth = np.log((yoy_next_4w + 5.0) / (yoy_last_4w + 5.0))
    else:
        yoy_growth = np.zeros(posts.shape[1], dtype=np.float32)

    doy = d.day_of_year
    snap = pd.DataFrame({
        "date": d.strftime("%Y-%m-%d"),
        "topic_id": posts.columns,
        "prev_4w": prev_4w,
        "last_4w": last_4w,
        "prior_8w": prev_4w + last_4w,
        "momentum": (last_4w + 5.0) / (prev_4w + 5.0),
        "log_last_4w": np.log1p(last_4w),
        "log_momentum": np.log((last_4w + 5.0) / (prev_4w + 5.0)),
        "log_vs_12w": np.log((last_4w + 5.0) / (last_12w + 5.0)),
        "log_vs_24w": np.log((last_4w + 5.0) / (last_24w + 5.0)),
        "log_vs_52w": np.log((last_4w + 5.0) / (last_52w + 5.0)),
        "log_1w_vs_4w": np.log((last_1w * 4.0 + 5.0) / (last_4w + 5.0)),
        "log_2w_vs_4w": np.log((last_2w * 2.0 + 5.0) / (last_4w + 5.0)),
        "log_creator_mom": np.log((c_last_4w + 5.0) / (c_prev_4w + 5.0)),
        "creator_vs_12w": np.log((c_last_4w + 5.0) / (c_last_12w + 5.0)),
        "posts_per_creator_day": last_4w / (c_last_4w + 1.0),
        "yoy_log_growth": yoy_growth,
        "zscore_24w": (last_4w - mean_24w) / (std_24w + 5.0),
        "cv_24w": std_24w / (mean_24w + 5.0),
        "sin_doy": np.full(posts.shape[1], math.sin(2 * math.pi * doy / 365.25), dtype=np.float32),
        "cos_doy": np.full(posts.shape[1], math.cos(2 * math.pi * doy / 365.25), dtype=np.float32),
    })

    # PS p.14: topic needs >= 10 posts in prior 8 weeks to count
    snap = snap[snap["prior_8w"] >= 10].copy()

    if with_target:
        next_4w = window_sum(posts, d, 28)[snap.index.to_numpy()]
        snap["next_4w"] = next_4w
        snap["true_growth"] = (snap["next_4w"] + 5.0) / (snap["last_4w"] + 5.0)
        snap["log_target"] = np.log(snap["true_growth"])

        n_win = math.ceil(0.20 * len(snap))
        winners = set(
            snap.sort_values(["true_growth", "topic_id"], ascending=[False, True])
            .head(n_win)["topic_id"]
        )
        snap["is_winner"] = snap["topic_id"].isin(winners)

    return snap.reset_index(drop=True)


def fit_models(train_df: pd.DataFrame) -> tuple[object, lgb.LGBMRegressor]:
    """Fit Ridge (on YoY-complete rows) and LightGBM regressor (on all train rows)."""
    train_yoy = train_df[pd.to_datetime(train_df["date"]) >= pd.Timestamp("2025-02-01")]
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    ridge.fit(train_yoy[FEATURES], train_yoy["log_target"])

    gbm = lgb.LGBMRegressor(
        n_estimators=150, learning_rate=0.05, num_leaves=15, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1,
    )
    gbm.fit(train_df[FEATURES], train_df["log_target"])
    return ridge, gbm


def predict_blend(ridge: object, gbm: lgb.LGBMRegressor, snap: pd.DataFrame) -> np.ndarray:
    return 0.5 * ridge.predict(snap[FEATURES]) + 0.5 * gbm.predict(snap[FEATURES])


def save_artifact(ridge: object, gbm: lgb.LGBMRegressor, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"ridge": ridge, "gbm": gbm, "features": FEATURES, "train_end": str(TRAIN_END.date())}, path)


def load_artifact(path: Path = MODEL_PATH) -> tuple[object, lgb.LGBMRegressor]:
    if not path.exists():
        posts, creators = load_daily_grids()
        train_dates = pd.date_range("2024-06-21", TRAIN_END, freq="7D")
        train_df = pd.concat(
            [make_snapshot(posts, creators, d.strftime("%Y-%m-%d")) for d in train_dates],
            ignore_index=True,
        )
        ridge, gbm = fit_models(train_df)
        save_artifact(ridge, gbm, path)
        return ridge, gbm
    bundle = joblib.load(path)
    return bundle["ridge"], bundle["gbm"]


def _sanitize_titles_for_topic_map(posts: pd.DataFrame | Iterable[dict[str, Any]]) -> Any:
    """Replace None/NaN/pd.NA titles with empty strings before calling frozen topic_map."""
    if isinstance(posts, pd.DataFrame):
        if "title" in posts.columns and posts["title"].isna().any():
            out = posts.copy()
            out["title"] = out["title"].fillna("").astype(str)
            return out
        return posts
    rows = []
    for row in posts:
        r = dict(row)
        t = r.get("title")
        if t is None or (isinstance(t, (float, np.floating)) and math.isnan(t)) or pd.isna(t):
            r["title"] = ""
        else:
            r["title"] = str(t)
        rows.append(r)
    return rows


def topic_map(posts: pd.DataFrame | Iterable[dict[str, Any]], as_of: Any = None, enable_content_cache: bool = False) -> Any:
    """Re-export of `ml.topics.topic_mapper.topic_map` for `backend/bridge/app.py` (with NaN-title safety)."""
    from ml.topics.topic_mapper import topic_map as _tm

    return _tm(_sanitize_titles_for_topic_map(posts), as_of=as_of, enable_content_cache=enable_content_cache)


def forecast(posts: pd.DataFrame | Iterable[dict[str, Any]], as_of: Any) -> pd.DataFrame:
    """
    Exact Team Plan (p. 8-9) Python contract:
        forecast(posts, as_of) -> DataFrame(['topic_id', 'label', 'growth'])

    Strictly excludes `published_at >= as_of`, runs `topic_map(posts, as_of)` live on
    whatever `posts` table is passed in (no precomputed cache on altered data), and
    ranks active topics (`>= 10` posts in prior 8 weeks) descending by predicted growth.
    """
    empty = pd.DataFrame(columns=["topic_id", "label", "growth"])
    df = posts.copy() if isinstance(posts, pd.DataFrame) else pd.DataFrame(list(posts))
    if df.empty:
        return empty

    cutoff = pd.Timestamp(as_of)
    cutoff_utc = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
    dt_utc = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df = df.loc[dt_utc.notna() & (dt_utc < cutoff_utc)].copy()
    if df.empty:
        return empty

    if "title" in df.columns:
        df["title"] = df["title"].fillna("").astype(str)
    else:
        df["title"] = ""

    # Call live topic mapper (enforces published_at < as_of and hashes titles, never post_id)
    pairs = topic_map(df, as_of=cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ"))
    if not isinstance(pairs, pd.DataFrame):
        pairs = pd.DataFrame(pairs)
    if pairs.empty:
        return empty

    df["post_id"] = df["post_id"].astype(str)
    df["date"] = pd.to_datetime(df["published_at"], utc=True).dt.tz_convert(None).dt.normalize()
    pairs["post_id"] = pairs["post_id"].astype(str)
    merged = pairs.merge(df[["post_id", "creator_id", "date"]], on="post_id", how="inner")
    if merged.empty:
        return empty

    daily = (
        merged.groupby(["topic_id", "date"], as_index=False)
        .agg(posts=("post_id", "count"), creators=("creator_id", "nunique"))
    )
    labels = _load_topic_labels()
    all_topics = sorted(labels.keys())
    end_day = cutoff_utc.tz_convert(None).normalize() - pd.Timedelta(days=1)
    start_day = min(daily["date"].min(), end_day - pd.Timedelta(days=56))
    full_days = pd.date_range(start_day, end_day, freq="D")

    p_grid = (
        daily.pivot_table(index="date", columns="topic_id", values="posts", aggfunc="sum", fill_value=0)
        .reindex(index=full_days, columns=all_topics, fill_value=0)
    )
    c_grid = (
        daily.pivot_table(index="date", columns="topic_id", values="creators", aggfunc="sum", fill_value=0)
        .reindex(index=full_days, columns=all_topics, fill_value=0)
    )

    snap = make_snapshot(p_grid, c_grid, cutoff_utc.tz_convert(None).normalize().strftime("%Y-%m-%d"), with_target=False)
    if snap.empty:
        return empty

    ridge, gbm = load_artifact()
    raw_log_growth = np.nan_to_num(predict_blend(ridge, gbm, snap), nan=0.0, posinf=20.0, neginf=-20.0)
    snap["growth"] = np.exp(np.clip(raw_log_growth, -20.0, 20.0)).astype(np.float64)
    snap["label"] = snap["topic_id"].map(labels).fillna("")
    return (
        snap.sort_values(["growth", "topic_id"], ascending=[False, True])[["topic_id", "label", "growth"]]
        .reset_index(drop=True)
    )


def score_top10(snap: pd.DataFrame, score_col: str) -> int:
    picks = (
        snap.sort_values([score_col, "topic_id"], ascending=[False, True])
        .head(10)["topic_id"]
        .tolist()
    )
    winners = set(snap.loc[snap["is_winner"], "topic_id"])
    return sum(t in winners for t in picks)


def main():
    posts, creators = load_daily_grids()
    train_dates = pd.date_range("2024-06-21", TRAIN_END, freq="7D")
    train_df = pd.concat(
        [make_snapshot(posts, creators, d.strftime("%Y-%m-%d")) for d in train_dates],
        ignore_index=True,
    )
    ridge, gbm = fit_models(train_df)
    save_artifact(ridge, gbm)
    tune_snaps = [make_snapshot(posts, creators, d) for d in TUNE_DATES]

    rand_avg = sum(10.0 * int(s["is_winner"].sum()) / len(s) for s in tune_snaps) / len(tune_snaps)
    for s in tune_snaps:
        s["pred_ridge"] = ridge.predict(s[FEATURES])
        s["pred_lgbm"] = gbm.predict(s[FEATURES])
        s["pred_blend"] = 0.5 * s["pred_ridge"] + 0.5 * s["pred_lgbm"]

    print(f"Loaded: {posts.shape[0]} days x {posts.shape[1]} topics | "
          f"Train: {len(train_dates)} dates ({len(train_df):,} rows, <= {TRAIN_END.date()})")
    print(f"Saved frozen artifact: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1024:.1f} KB)\n")
    print("=== Official 5 Tuning Dates (2026-08-07 -> 2026-09-04, hits/10) ===")
    print(f"{'Random (PS baseline)':<24} avg = {rand_avg:.2f} / 10")
    for col, label in [
        ("momentum", "Momentum (PS baseline)"),
        ("pred_ridge", "Ridge (15 features)"),
        ("pred_lgbm", "LightGBM (15 features)"),
        ("pred_blend", "Blend 50/50 (v1 final)"),
    ]:
        hits = [score_top10(s, col) for s in tune_snaps]
        print(f"{label:<24} avg = {sum(hits)/len(hits):.2f} / 10   {hits}")


if __name__ == "__main__":
    main()
