"""
Trend Scout v2 (`ml/trend.py`) — Member 1 contract-ready module.

Backend contract (Team Plan p. 8-9):
    forecast(posts, as_of) -> DataFrame(['topic_id', 'label', 'growth'])

Guarantees:
- Strictly ignores every post with `published_at >= as_of` (no future leakage).
- Calls `ml.topics.topic_mapper.topic_map(posts, as_of)` dynamically on whatever
  `posts` table is passed in (never reuses precomputed counts on altered data).
- Uses 22 strictly past-only features (15 base + 7 true-window anti-spam /
  creator-adoption signals; zero `views` dependency).
- Loads frozen ExtraTrees + LogisticRegression(is_winner) + Ridge (calibration
  anchor) from `ml/artifacts/trend_model.joblib` (trained strictly on
  `train_seen <= 2026-07-10`).
- Local training / tuning (`python ml/trend.py`) uses
  `data/processed/topic_events_pretest.parquet` (or falls back to
  `topic_counts_pretest.parquet` only if events are absent).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
COUNTS = ROOT / "data" / "processed" / "topic_counts_pretest.parquet"
EVENTS = ROOT / "data" / "processed" / "topic_events_pretest.parquet"
TOPICS_CSV = ROOT / "ml" / "topics" / "topics.csv"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "trend_model.joblib"

# 5 weekly tuning forecast dates (2026-09-04 + 27 days = 2026-10-01, exact end of tuning)
TUNE_DATES = ["2026-08-07", "2026-08-14", "2026-08-21", "2026-08-28", "2026-09-04"]

# Latest train date whose next_4w answer key ends strictly before tuning (2026-08-06)
TRAIN_END = pd.Timestamp("2026-07-10")

BASE_FEATURES = [
    "log_last_4w", "log_momentum", "log_vs_12w", "log_vs_24w", "log_vs_52w",
    "log_1w_vs_4w", "log_2w_vs_4w", "log_creator_mom", "creator_vs_12w",
    "posts_per_creator_day", "yoy_log_growth", "zscore_24w", "cv_24w",
    "sin_doy", "cos_doy",
]

# 7 lean true-window anti-spam & organic creator-adoption signals (zero views needed)
SPAM_CORE_FEATURES = [
    "log_cap3_mom", "log_uniq_c_mom", "log_cap3_vs_raw_mom",
    "top1_sh_4w", "hhi_c_4w", "new_c_share_4w", "ret_c_rate",
]

FEATURES = BASE_FEATURES + SPAM_CORE_FEATURES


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


def _index_events(
    events: pd.DataFrame, min_day: pd.Timestamp, all_topics: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Pack sorted (topic_idx, creator_idx, day_offset) arrays for fast O(log N) window slicing."""
    if events.empty:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty, 1
    ev = events.sort_values("date").reset_index(drop=True)
    tid_map = {t: i for i, t in enumerate(all_topics)}
    ev_tid = ev["topic_id"].astype(str).map(tid_map)
    valid = ev_tid.notna().to_numpy()
    ev = ev.loc[valid]
    tid_arr = ev_tid.loc[valid].to_numpy(dtype=np.int32)
    cids = pd.Index(ev["creator_id"].astype(str).unique())
    cid_arr = cids.get_indexer(ev["creator_id"].astype(str)).astype(np.int32)
    day_arr = (pd.to_datetime(ev["date"]) - min_day).dt.days.to_numpy(dtype=np.int32)
    stride = max(int(cid_arr.max()) + 1, 1) if len(cid_arr) else 1
    return tid_arr, cid_arr, day_arr, stride


def load_events_and_grids(
    events_path: Path = EVENTS,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
    """Load pretest topic events and build dense daily grids + sorted event index."""
    ev = pd.read_parquet(events_path)
    ev["date"] = pd.to_datetime(ev["date"]).dt.normalize()
    ev["topic_id"] = ev["topic_id"].astype(str)
    ev["creator_id"] = ev["creator_id"].astype(str)
    ev["post_id"] = ev["post_id"].astype(str)

    daily = (
        ev.groupby(["topic_id", "date"], as_index=False)
        .agg(posts=("post_id", "count"), creators=("creator_id", "nunique"))
    )
    all_topics = sorted(_load_topic_labels().keys())
    full_days = pd.date_range(ev["date"].min(), ev["date"].max(), freq="D")
    posts = (
        daily.pivot_table(index="date", columns="topic_id", values="posts", aggfunc="sum", fill_value=0)
        .reindex(index=full_days, columns=all_topics, fill_value=0)
    )
    creators = (
        daily.pivot_table(index="date", columns="topic_id", values="creators", aggfunc="sum", fill_value=0)
        .reindex(index=full_days, columns=all_topics, fill_value=0)
    )
    ev_index = _index_events(ev, full_days.min(), all_topics)
    return posts, creators, ev_index


def window_sum(grid: pd.DataFrame, start: pd.Timestamp, days: int) -> np.ndarray:
    """Sum values over [start, start + days - 1] inclusive."""
    end = start + pd.Timedelta(days=days - 1)
    if grid.empty or start > grid.index.max() or end < grid.index.min():
        return np.zeros(grid.shape[1], dtype=np.float32)
    return grid.loc[start:end].sum(axis=0).to_numpy(dtype=np.float32)


def build_window_creator_features(
    ev_index: tuple[np.ndarray, np.ndarray, np.ndarray, int],
    d_idx: int,
    n_t: int,
    last_4w: np.ndarray,
    prev_4w: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute true-window anti-spam & organic creator-adoption signals strictly in [d-84, d-1]."""
    ev_tid, ev_cid, ev_day, stride = ev_index
    uniq_4w = np.zeros(n_t, dtype=np.float32)
    uniq_p4w = np.zeros(n_t, dtype=np.float32)
    cap3_4w = np.zeros(n_t, dtype=np.float32)
    cap3_p4w = np.zeros(n_t, dtype=np.float32)
    top1_sh = np.zeros(n_t, dtype=np.float32)
    hhi_4w = np.zeros(n_t, dtype=np.float32)
    new_c_sh = np.zeros(n_t, dtype=np.float32)
    ret_c_rate = np.zeros(n_t, dtype=np.float32)

    s_12 = int(np.searchsorted(ev_day, d_idx - 84, side="left"))
    s_p4 = int(np.searchsorted(ev_day, d_idx - 56, side="left"))
    s_l4 = int(np.searchsorted(ev_day, d_idx - 28, side="left"))
    e_d = int(np.searchsorted(ev_day, d_idx, side="left"))

    def agg_slice(lo: int, hi: int) -> tuple[np.ndarray, np.ndarray]:
        if hi <= lo:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        keys = ev_tid[lo:hi].astype(np.int64) * stride + ev_cid[lo:hi].astype(np.int64)
        return np.unique(keys, return_counts=True)

    k_l4, c_l4 = agg_slice(s_l4, e_d)
    k_p4, c_p4 = agg_slice(s_p4, s_l4)
    k_pr, _ = agg_slice(s_12, s_l4)  # [d-84, d-29]

    if len(k_l4):
        t_l4 = k_l4 // stride
        np.add.at(uniq_4w, t_l4, 1.0)
        np.add.at(cap3_4w, t_l4, np.minimum(c_l4, 3).astype(np.float32))
        tot_l4 = np.zeros(n_t, dtype=np.float32)
        np.add.at(tot_l4, t_l4, c_l4.astype(np.float32))
        mx_l4 = np.zeros(n_t, dtype=np.float32)
        np.maximum.at(mx_l4, t_l4, c_l4.astype(np.float32))
        sq_l4 = np.zeros(n_t, dtype=np.float32)
        np.add.at(sq_l4, t_l4, c_l4.astype(np.float32) ** 2)
        mask = tot_l4 > 0
        top1_sh[mask] = mx_l4[mask] / tot_l4[mask]
        hhi_4w[mask] = sq_l4[mask] / (tot_l4[mask] ** 2)

        is_old = np.isin(k_l4, k_pr)
        new_cnt = np.zeros(n_t, dtype=np.float32)
        np.add.at(new_cnt, t_l4[~is_old], 1.0)
        um = uniq_4w > 0
        new_c_sh[um] = new_cnt[um] / uniq_4w[um]

    if len(k_p4):
        t_p4 = k_p4 // stride
        np.add.at(uniq_p4w, t_p4, 1.0)
        np.add.at(cap3_p4w, t_p4, np.minimum(c_p4, 3).astype(np.float32))
        is_ret = np.isin(k_p4, k_l4)
        ret_cnt = np.zeros(n_t, dtype=np.float32)
        np.add.at(ret_cnt, t_p4[is_ret], 1.0)
        up = uniq_p4w > 0
        ret_c_rate[up] = ret_cnt[up] / uniq_p4w[up]

    raw_mom = np.log((last_4w + 5.0) / (prev_4w + 5.0))
    log_cap3_mom = np.log((cap3_4w + 5.0) / (cap3_p4w + 5.0))
    log_uniq_c_mom = np.log((uniq_4w + 5.0) / (uniq_p4w + 5.0))

    return {
        "log_cap3_mom": log_cap3_mom,
        "log_uniq_c_mom": log_uniq_c_mom,
        "log_cap3_vs_raw_mom": log_cap3_mom - raw_mom,
        "top1_sh_4w": top1_sh,
        "hhi_c_4w": hhi_4w,
        "new_c_share_4w": new_c_sh,
        "ret_c_rate": ret_c_rate,
    }


def make_snapshot(
    posts: pd.DataFrame,
    creators: pd.DataFrame,
    as_of: str,
    with_target: bool = True,
    ev_index: tuple[np.ndarray, np.ndarray, np.ndarray, int] | None = None,
) -> pd.DataFrame:
    """Build strictly past-only features for one forecast date (+ true growth if requested)."""
    d = pd.Timestamp(as_of).tz_localize(None).normalize()
    min_day = posts.index.min()
    n_t = posts.shape[1]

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
        yoy_growth = np.zeros(n_t, dtype=np.float32)

    if ev_index is not None:
        d_idx = (d - min_day).days
        spam = build_window_creator_features(ev_index, d_idx, n_t, last_4w, prev_4w)
    else:
        z0 = np.zeros(n_t, dtype=np.float32)
        spam = {k: z0 for k in SPAM_CORE_FEATURES}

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
        "sin_doy": np.full(n_t, math.sin(2 * math.pi * doy / 365.25), dtype=np.float32),
        "cos_doy": np.full(n_t, math.cos(2 * math.pi * doy / 365.25), dtype=np.float32),
        **spam,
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


def _safe_z(arr: np.ndarray) -> np.ndarray:
    a = np.nan_to_num(np.asarray(arr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if a.size <= 1:
        return np.zeros_like(a)
    sd = float(a.std())
    if not math.isfinite(sd) or sd < 1e-8:
        return np.zeros_like(a)
    return (a - float(a.mean())) / sd


def fit_models(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit ExtraTreesRegressor + LogisticRegression(is_winner) + Ridge (calibration anchor)."""
    X_all = train_df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    y_all = train_df["log_target"].to_numpy(dtype=np.float32)
    yw_all = train_df["is_winner"].to_numpy(dtype=np.int32)

    yoy_m = (pd.to_datetime(train_df["date"]) >= pd.Timestamp("2025-02-01")).to_numpy()
    X_yoy = X_all[yoy_m] if yoy_m.sum() > 200 else X_all
    y_yoy = y_all[yoy_m] if yoy_m.sum() > 200 else y_all

    ridge = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X_yoy, y_yoy)
    et = ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=20, max_features=0.6,
        n_jobs=-1, random_state=42,
    ).fit(X_all, y_all)
    logreg = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000)).fit(X_all, yw_all)
    return {
        "ridge": ridge,
        "et": et,
        "logreg": logreg,
        "features": FEATURES,
        "train_end": str(TRAIN_END.date()),
        "version": "v2_spam_core_et_lr",
    }


def predict_calibrated_log_growth(bundle: dict[str, Any], snap: pd.DataFrame) -> np.ndarray:
    """
    Order topics by 50/50 within-date z-blend of ExtraTrees + LogReg(is_winner),
    mapped cleanly onto the calibrated (mean, std) log-growth scale of Ridge + ExtraTrees.
    """
    feats = bundle["features"]
    X = snap[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    p_ridge = np.nan_to_num(bundle["ridge"].predict(X), nan=0.0, posinf=20.0, neginf=-20.0)
    p_et = np.nan_to_num(bundle["et"].predict(X), nan=0.0, posinf=20.0, neginf=-20.0)
    p_lr = np.nan_to_num(bundle["logreg"].predict_proba(X)[:, 1], nan=0.5, posinf=1.0, neginf=0.0)

    cal = 0.5 * p_ridge + 0.5 * p_et
    if len(snap) <= 1:
        return cal
    mu = float(np.mean(cal))
    sd = float(np.std(cal))
    if not math.isfinite(sd) or sd < 1e-8:
        return cal
    rank_z = 0.5 * _safe_z(p_et) + 0.5 * _safe_z(p_lr)
    return mu + sd * _safe_z(rank_z)


def save_artifact(bundle: dict[str, Any], path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path, compress=3)


def load_artifact(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        posts, creators, ev_index = load_events_and_grids()
        train_dates = pd.date_range("2024-06-21", TRAIN_END, freq="7D")
        train_df = pd.concat(
            [make_snapshot(posts, creators, d.strftime("%Y-%m-%d"), ev_index=ev_index) for d in train_dates],
            ignore_index=True,
        )
        bundle = fit_models(train_df)
        save_artifact(bundle, path)
        return bundle
    return joblib.load(path)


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

    ev_index = _index_events(merged, start_day, all_topics)
    snap = make_snapshot(
        p_grid,
        c_grid,
        cutoff_utc.tz_convert(None).normalize().strftime("%Y-%m-%d"),
        with_target=False,
        ev_index=ev_index,
    )
    if snap.empty:
        return empty

    bundle = load_artifact()
    raw_log_growth = np.nan_to_num(
        predict_calibrated_log_growth(bundle, snap), nan=0.0, posinf=20.0, neginf=-20.0
    )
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


def _walk_forward_cv(df: pd.DataFrame, val_starts: pd.DatetimeIndex) -> dict[str, dict[str, Any]]:
    parts = []
    for vs in val_starts:
        ve = vs + pd.Timedelta(days=27)
        tr = df[df["dt"] <= (vs - pd.Timedelta(days=28))]
        va = df[(df["dt"] >= vs) & (df["dt"] <= ve)].copy()
        if va.empty:
            continue
        bundle = fit_models(tr)
        X_va = va[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        va["pred_ridge"] = bundle["ridge"].predict(X_va)
        va["pred_et"] = bundle["et"].predict(X_va)
        va["pred_lr"] = bundle["logreg"].predict_proba(X_va)[:, 1]
        va["pred_v2"] = predict_calibrated_log_growth(bundle, va)
        parts.append(va)
    cv = pd.concat(parts, ignore_index=True)
    dates = sorted(cv["date"].unique())
    rand_pd = np.array([10.0 * int(cv[cv["date"] == d]["is_winner"].sum()) / len(cv[cv["date"] == d]) for d in dates])
    mom_pd = np.array([score_top10(cv[cv["date"] == d], "momentum") for d in dates], dtype=np.float64)

    out: dict[str, dict[str, Any]] = {}
    for col in ("momentum", "pred_ridge", "pred_et", "pred_lr", "pred_v2"):
        hits = np.array([score_top10(cv[cv["date"] == d], col) for d in dates], dtype=np.float64)
        wa = np.array([hits[i:i+5].mean() for i in range(len(hits) - 4)])
        phases = [float(hits[p::4].mean()) for p in range(4)]
        wb = int(sum(wa[i] > rand_pd[i:i+5].mean() and wa[i] > mom_pd[i:i+5].mean() for i in range(len(wa))))
        out[col] = {
            "cv54": float(hits.mean()),
            "ind_p0": phases[0],
            "ind_4ph": float(np.mean(phases)),
            "cv50": float(wa.mean()),
            "min": float(wa.min()),
            "max": float(wa.max()),
            "beat": f"{wb}/{len(wa)}",
            "rand_avg": float(rand_pd.mean()),
        }
    return out


def main():
    posts, creators, ev_index = load_events_and_grids()
    train_dates = pd.date_range("2024-06-21", TRAIN_END, freq="7D")
    train_df = pd.concat(
        [make_snapshot(posts, creators, d.strftime("%Y-%m-%d"), ev_index=ev_index) for d in train_dates],
        ignore_index=True,
    )
    train_df["dt"] = pd.to_datetime(train_df["date"])
    bundle = fit_models(train_df)
    save_artifact(bundle)

    tune_snaps = [make_snapshot(posts, creators, d, ev_index=ev_index) for d in TUNE_DATES]
    rand_avg = sum(10.0 * int(s["is_winner"].sum()) / len(s) for s in tune_snaps) / len(tune_snaps)
    for s in tune_snaps:
        X = s[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
        s["pred_ridge"] = bundle["ridge"].predict(X)
        s["pred_et"] = bundle["et"].predict(X)
        s["pred_lr"] = bundle["logreg"].predict_proba(X)[:, 1]
        s["pred_v2"] = predict_calibrated_log_growth(bundle, s)

    print(f"Loaded: {posts.shape[0]} days x {posts.shape[1]} topics | "
          f"Train: {len(train_dates)} dates ({len(train_df):,} rows, <= {TRAIN_END.date()}) | "
          f"Features: {len(FEATURES)} (15 base + {len(SPAM_CORE_FEATURES)} anti-spam/adoption)")
    print(f"Saved frozen artifact: {MODEL_PATH} ({MODEL_PATH.stat().st_size / (1024*1024):.2f} MB)\n")

    val_starts = pd.date_range("2025-07-04", TRAIN_END, freq="28D")
    cv = _walk_forward_cv(train_df, val_starts)
    print("=== 1-Year Walk-Forward CV (2025-07-04 -> 2026-07-10, 54 weekly / 50 rolling 5w) ===")
    print(f"{'Random (PS baseline)':<28} CV54 = {cv['momentum']['rand_avg']:.3f}")
    for col, label in [
        ("momentum", "Momentum (PS baseline)"),
        ("pred_ridge", "Ridge (cal anchor, 22f)"),
        ("pred_et", "ExtraTrees (22f)"),
        ("pred_lr", "LogReg is_winner (22f)"),
        ("pred_v2", "ET+LogReg z-blend (v2)"),
    ]:
        m = cv[col]
        print(f"{label:<28} CV54={m['cv54']:.3f} IND4={m['ind_4ph']:.3f}(p0={m['ind_p0']:.2f}) "
              f"CV50={m['cv50']:.3f} min={m['min']:.2f} max={m['max']:.2f} beat={m['beat']}")

    print("\n=== Official 5 Tuning Dates (2026-08-07 -> 2026-09-04, hits/10) ===")
    print(f"{'Random (PS baseline)':<28} avg = {rand_avg:.2f} / 10")
    for col, label in [
        ("momentum", "Momentum (PS baseline)"),
        ("pred_ridge", "Ridge (cal anchor, 22f)"),
        ("pred_et", "ExtraTrees (22f)"),
        ("pred_lr", "LogReg is_winner (22f)"),
        ("pred_v2", "ET+LogReg z-blend (v2)"),
    ]:
        hits = [score_top10(s, col) for s in tune_snaps]
        print(f"{label:<28} avg = {sum(hits)/len(hits):.2f} / 10   {hits}")


if __name__ == "__main__":
    main()
