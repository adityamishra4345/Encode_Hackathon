"""Trend Scout v1: past-only features + Ridge/LightGBM blend on daily topic counts."""
import math
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
COUNTS = ROOT / "data" / "processed" / "topic_counts_pretest.parquet"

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
    return grid.loc[start:end].sum(axis=0).to_numpy(dtype=np.float32)


def make_snapshot(
    posts: pd.DataFrame, creators: pd.DataFrame, as_of: str, with_target: bool = True
) -> pd.DataFrame:
    """Build strictly past-only features for one forecast date (+ true growth if requested)."""
    d = pd.Timestamp(as_of)
    min_day = posts.index.min()

    last_1w = window_sum(posts, d - pd.Timedelta(days=7), 7)
    last_2w = window_sum(posts, d - pd.Timedelta(days=14), 14)
    last_4w = window_sum(posts, d - pd.Timedelta(days=28), 28)       # [d-28, d-1]
    prev_4w = window_sum(posts, d - pd.Timedelta(days=56), 28)       # [d-56, d-29]
    last_12w = window_sum(posts, d - pd.Timedelta(days=84), 84) / 3.0
    last_24w = window_sum(posts, d - pd.Timedelta(days=168), 168) / 6.0

    # Expanding-safe 52-week average 4-week pace (strictly past)
    avail_52 = min(364, max(28, (d - min_day).days))
    last_52w = window_sum(posts, d - pd.Timedelta(days=avail_52), avail_52) / (avail_52 / 28.0)

    # 6 prior 4-week blocks for z-score & volatility (strictly past)
    blocks_24w = np.stack(
        [window_sum(posts, d - pd.Timedelta(days=28 * (k + 1)), 28) for k in range(6)],
        axis=0,
    )
    mean_24w = blocks_24w.mean(axis=0)
    std_24w = blocks_24w.std(axis=0)

    # Daily-creator-day sums (fast proxy for creator spread vs single-creator bursts)
    c_last_4w = window_sum(creators, d - pd.Timedelta(days=28), 28)
    c_prev_4w = window_sum(creators, d - pd.Timedelta(days=56), 28)
    c_last_12w = window_sum(creators, d - pd.Timedelta(days=84), 84) / 3.0

    # Same 4-week transition 1 year earlier (strictly past)
    yoy_prev_start = d - pd.Timedelta(days=393)
    if yoy_prev_start >= min_day:
        yoy_last_4w = window_sum(posts, yoy_prev_start, 28)
        yoy_next_4w = window_sum(posts, d - pd.Timedelta(days=365), 28)
        yoy_growth = np.log((yoy_next_4w + 5.0) / (yoy_last_4w + 5.0))
    else:
        yoy_growth = np.zeros(posts.shape[1], dtype=np.float32)

    doy = d.day_of_year
    snap = pd.DataFrame({
        "date": as_of,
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


def score_top10(snap: pd.DataFrame, score_col: str) -> int:
    picks = (
        snap.sort_values([score_col, "topic_id"], ascending=[False, True])
        .head(10)["topic_id"]
        .tolist()
    )
    winners = set(snap.loc[snap["is_winner"], "topic_id"])
    return sum(t in winners for t in picks)


def forecast_trends(as_of: str, counts_path: Path = COUNTS, top_n: int = 10) -> pd.DataFrame:
    """Reusable helper for planner/UI: train strictly before as_of and rank topics."""
    posts, creators = load_daily_grids(counts_path)
    cut = pd.Timestamp(as_of) - pd.Timedelta(days=28)
    train_dates = pd.date_range("2024-06-21", cut, freq="7D")
    train_df = pd.concat(
        [make_snapshot(posts, creators, d.strftime("%Y-%m-%d")) for d in train_dates],
        ignore_index=True,
    )
    ridge, gbm = fit_models(train_df)
    snap = make_snapshot(posts, creators, as_of, with_target=False)
    snap["pred_log_growth"] = predict_blend(ridge, gbm, snap)
    snap["pred_growth"] = np.exp(snap["pred_log_growth"])
    return (
        snap.sort_values(["pred_log_growth", "topic_id"], ascending=[False, True])
        .head(top_n)[["topic_id", "last_4w", "prev_4w", "momentum", "pred_growth"]]
        .reset_index(drop=True)
    )


def main():
    posts, creators = load_daily_grids()
    train_dates = pd.date_range("2024-06-21", TRAIN_END, freq="7D")
    train_df = pd.concat(
        [make_snapshot(posts, creators, d.strftime("%Y-%m-%d")) for d in train_dates],
        ignore_index=True,
    )
    ridge, gbm = fit_models(train_df)
    tune_snaps = [make_snapshot(posts, creators, d) for d in TUNE_DATES]

    rand_avg = sum(10.0 * int(s["is_winner"].sum()) / len(s) for s in tune_snaps) / len(tune_snaps)
    for s in tune_snaps:
        s["pred_ridge"] = ridge.predict(s[FEATURES])
        s["pred_lgbm"] = gbm.predict(s[FEATURES])
        s["pred_blend"] = 0.5 * s["pred_ridge"] + 0.5 * s["pred_lgbm"]

    print(f"Loaded: {posts.shape[0]} days x {posts.shape[1]} topics | "
          f"Train: {len(train_dates)} dates ({len(train_df):,} rows, <= {TRAIN_END.date()})\n")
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

    # Show top 5 picks on the latest tuning date for readability
    topics_meta = pd.read_csv(ROOT / "ml" / "topics" / "topics.csv").set_index("topic_id")
    last = tune_snaps[-1].sort_values(["pred_blend", "topic_id"], ascending=[False, True]).head(5).copy()
    last["label"] = topics_meta.loc[last["topic_id"], "label"].values
    last["pred_growth"] = np.exp(last["pred_blend"])
    print(f"\nSample top 5 picks on {TUNE_DATES[-1]}:")
    print(last[["topic_id", "label", "last_4w", "pred_growth", "true_growth", "is_winner"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
