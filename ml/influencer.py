"""
Influencer Intel v1 (`ml/influencer.py`) — Member 1 contract-ready, CPU-only module.

Backend contracts (Team Plan p. 8-9):
    predict_creators(posts, as_of)
        -> DataFrame(['creator_id', 'usual_result', 'log_low', 'log_mid', 'log_high', 'history_posts'])
    predict_posts(posts, as_of)
        -> DataFrame(['post_id', 'creator_id', 'published_at', 'usual_result', 'log_low', 'log_mid', 'log_high', 'history_posts'])

Anti-leakage guarantees (PS p.12 Rule 4 & Team Plan p.8-9):
- Strictly excludes every post with `published_at >= as_of`.
- View-based features & `usual_result` strictly use posts with `published_at <= t - 7 days`.
- NEVER uses `followers`, `price_per_post_inr`, or `creator_id` as model inputs.
- Never caches by `post_id` — computes features dynamically on whatever `posts` table is passed in.
- Frozen models in `ml/artifacts/influencer_models.joblib` are trained strictly on `train_seen`.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Iterable

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
POSTS_PATH = ROOT / "data" / "processed" / "posts.parquet"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "influencer_models.joblib"
LAG_SEC = 7 * 86400

HASHTAG_RE = re.compile(r"#\w+")
SHORTS_TAG_RE = re.compile(r"#shorts?\b|\bshorts\b", re.IGNORECASE)
PART_SERIES_RE = re.compile(r"\b(part|pt|ep|episode|day|vlog|chapter|season|round)\s*#?\d+", re.IGNORECASE)
VS_RE = re.compile(r"\bvs\.?\b|\bversus\b", re.IGNORECASE)
REVIEW_RE = re.compile(r"\b(review|unboxing|first\s+look|comparison|test)\b", re.IGNORECASE)
LIVE_RE = re.compile(r"\blive\b|\bstream\b", re.IGNORECASE)
TUTORIAL_RE = re.compile(r"\b(how\s+to|tutorial|guide|tips|tricks|hack|hacks|diy|kaise)\b", re.IGNORECASE)
OFFICIAL_RE = re.compile(r"\b(official|trailer|teaser|highlights|full\s+match|full\s+video|recap)\b", re.IGNORECASE)
NEWS_RE = re.compile(r"\b(breaking|news|update|alert|leaked?|latest|today)\b", re.IGNORECASE)
YEAR_RE = re.compile(r"\b202[3-7]\b")
MONEY_RE = re.compile(r"(\$|₹|rs\.?|lakh|crore|budget|cheap|under\s+\d+|free|\bprice\b)", re.IGNORECASE)
DEVA_RE = re.compile(r"[\u0900-\u097F]")

HIST_FEATS = [
    "log_hist_posts", "log_usual_10", "log_mean_10",
    "r_last1_vs_10", "r_last2_vs_10", "r_last3_vs_10", "r_med5_vs_10",
    "r_mean10_vs_med10", "r_trim10_vs_med10",
    "r_med15_vs_10", "r_med20_vs_10", "r_med30_vs_10", "r_med50_vs_10", "r_med100_vs_10",
    "r_mean_all_vs_10", "r_med_all_vs_10",
    "r_ewma_fast_vs_10", "r_ewma_slow_vs_10", "r_ewma_diff",
    "past_y_mean_10", "past_y_med_10", "past_y_mean_20", "past_y_std_20", "past_y_mean_all",
    "std_log_10", "iqr_log_10", "q10_rel_10", "q25_rel_10", "q75_rel_10", "q90_rel_10",
    "min_log_10", "max_log_10", "range_log_10",
    "std_log_20", "q10_rel_20", "q90_rel_20", "iqr_log_20", "skew_20",
    "frac_above_u10_10", "frac_above_2x_20", "frac_below_half_20",
    "std_log_all", "trend_slope_10", "trend_slope_20",
    "log_days_since_allowed", "log_days_since_prev", "gap_vs_med_gap",
    "posts_7d", "posts_14d", "posts_30d", "posts_90d", "posts_180d",
    "cadence_accel_30_90", "past_med_gap_days", "past_gap_std",
    "hour_diff_from_med", "past_dow_ratio", "past_dow_count",
    "past_short_share_10", "past_short_share_30", "past_short_share_all",
    "past_short_std", "past_long_std", "past_short_vs_long_gap",
    "dow_sin", "dow_cos", "hour_sin", "hour_cos", "month_sin", "month_cos",
]

POST_FEATS = HIST_FEATS + [
    "is_short", "log_duration", "is_same_fmt_as_last", "is_same_fmt_as_prev", "fmt_recency_days",
    "dur_vs_past_med_dur", "dur_vs_prev_dur", "dur_log_zscore",
    "fmt_count_this", "fmt_share_this", "fmt_ratio_raw", "fmt_ratio_shrunk",
    "fmt_med5_ratio", "fmt_med10_ratio", "fmt_med30_ratio", "fmt_ewma_ratio",
    "fmt_std", "fmt_q10_rel", "fmt_q90_rel", "fmt_iqr",
    "past_short_ratio", "past_long_ratio", "has_fmt_hist",
    "dur_bk_count", "dur_bk_ratio_shrunk", "dur_bk_std",
    "title_len", "word_count", "avg_word_len", "hashtag_count", "has_shorts_tag",
    "has_question", "has_exclaim", "has_number", "has_pipe_colon",
    "upper_ratio", "non_ascii_ratio", "has_devanagari", "has_emoji_like",
    "is_part_series", "is_vs", "is_review", "is_live", "is_tutorial",
    "is_official", "is_news", "has_year", "has_money", "is_all_caps",
]

_NON_COMPUTED_COLS = {
    "is_short", "log_duration", "dow_sin", "dow_cos", "hour_sin", "hour_cos",
    "month_sin", "month_cos", "title_len", "word_count", "avg_word_len",
    "hashtag_count", "has_shorts_tag", "has_question", "has_exclaim",
    "has_number", "has_pipe_colon", "upper_ratio", "non_ascii_ratio",
    "has_devanagari", "has_emoji_like", "is_part_series", "is_vs",
    "is_review", "is_live", "is_tutorial", "is_official", "is_news",
    "has_year", "has_money", "is_all_caps",
}


def _dur_bucket(sec: float) -> int:
    if sec <= 0:
        return 0
    if sec < 30:
        return 1
    if sec <= 65:
        return 2
    if sec <= 300:
        return 3
    if sec <= 900:
        return 4
    return 5


def _title_features(titles: list[str]) -> dict[str, np.ndarray]:
    n = len(titles)
    keys = [
        "title_len", "word_count", "avg_word_len", "hashtag_count", "has_shorts_tag",
        "has_question", "has_exclaim", "has_number", "has_pipe_colon",
        "upper_ratio", "non_ascii_ratio", "has_devanagari", "has_emoji_like",
        "is_part_series", "is_vs", "is_review", "is_live", "is_tutorial",
        "is_official", "is_news", "has_year", "has_money", "is_all_caps",
    ]
    out = {k: np.zeros(n, dtype=np.float32) for k in keys}
    for i, raw in enumerate(titles):
        s = "" if raw is None else str(raw)
        L = len(s)
        out["title_len"][i] = L
        if L == 0:
            continue
        words = s.split()
        nw = len(words)
        out["word_count"][i] = nw
        out["avg_word_len"][i] = (L / nw) if nw > 0 else 0.0
        out["hashtag_count"][i] = len(HASHTAG_RE.findall(s))
        if SHORTS_TAG_RE.search(s): out["has_shorts_tag"][i] = 1.0
        if "?" in s: out["has_question"][i] = 1.0
        if "!" in s: out["has_exclaim"][i] = 1.0
        if any(ch.isdigit() for ch in s): out["has_number"][i] = 1.0
        if "|" in s or ":" in s: out["has_pipe_colon"][i] = 1.0
        if DEVA_RE.search(s): out["has_devanagari"][i] = 1.0
        if PART_SERIES_RE.search(s): out["is_part_series"][i] = 1.0
        if VS_RE.search(s): out["is_vs"][i] = 1.0
        if REVIEW_RE.search(s): out["is_review"][i] = 1.0
        if LIVE_RE.search(s): out["is_live"][i] = 1.0
        if TUTORIAL_RE.search(s): out["is_tutorial"][i] = 1.0
        if OFFICIAL_RE.search(s): out["is_official"][i] = 1.0
        if NEWS_RE.search(s): out["is_news"][i] = 1.0
        if YEAR_RE.search(s): out["has_year"][i] = 1.0
        if MONEY_RE.search(s): out["has_money"][i] = 1.0
        alpha = upper = non_ascii = emoji_like = 0
        for ch in s:
            o = ord(ch)
            if ch.isalpha():
                alpha += 1
                if ch.isupper():
                    upper += 1
            if o > 127:
                non_ascii += 1
            if o >= 0x1F300:
                emoji_like += 1
        if alpha > 0:
            ur = upper / alpha
            out["upper_ratio"][i] = ur
            if ur > 0.85 and alpha >= 4:
                out["is_all_caps"][i] = 1.0
        out["non_ascii_ratio"][i] = non_ascii / L
        out["has_emoji_like"][i] = 1.0 if emoji_like > 0 else 0.0
    return out


def _normalize_posts(posts: pd.DataFrame | Iterable[dict[str, Any]]) -> pd.DataFrame:
    df = posts.copy() if isinstance(posts, pd.DataFrame) else pd.DataFrame(list(posts))
    if df.empty:
        return df
    df["post_id"] = df["post_id"].astype(str)
    df["creator_id"] = df["creator_id"].astype(str)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df = df.loc[df["published_at"].notna()].copy()
    df["views"] = (
        pd.to_numeric(df["views"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
        .astype(np.float64)
    )
    if "duration_second" not in df.columns:
        df["duration_second"] = 0.0
    else:
        df["duration_second"] = pd.to_numeric(df["duration_second"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if "is_short" not in df.columns:
        df["is_short"] = False
    df["is_short"] = df["is_short"].fillna(False).astype(np.float32)
    if "title" not in df.columns:
        df["title"] = ""
    else:
        df["title"] = df["title"].fillna("").astype(str)
    return df


def _to_utc_ts(val: Any) -> pd.Timestamp:
    ts = pd.Timestamp(val)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def build_features(
    df: pd.DataFrame,
    max_hist_override: int | None = None,
    query_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Build strictly 7-day-lag tabular features per eligible post (>= 10 allowed prior posts).
    If `query_mask` is provided (length == len(df)), computes full rows only where True
    (fast path for `predict_creators`!).
    """
    df = df.copy()
    if query_mask is not None:
        df["_is_query"] = np.asarray(query_mask, dtype=bool)
    else:
        df["_is_query"] = True

    df = df.sort_values(["creator_id", "published_at", "post_id"]).reset_index(drop=True)
    n = len(df)
    if n == 0:
        return pd.DataFrame()

    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    ts_sec = (df["published_at"] - epoch).dt.total_seconds().to_numpy(dtype=np.float64)
    views = df["views"].to_numpy(dtype=np.float64)
    logv = np.log1p(views)
    dur = df["duration_second"].to_numpy(dtype=np.float64)
    logd = np.log1p(dur)
    ish = df["is_short"].to_numpy(dtype=np.float32)
    dw_arr = df["published_at"].dt.day_of_week.to_numpy(dtype=np.int32)
    hr_arr = df["published_at"].dt.hour.to_numpy(dtype=np.int32)
    bk_arr = np.array([_dur_bucket(x) for x in dur], dtype=np.int32)
    is_q = df["_is_query"].to_numpy(dtype=bool)

    feat_names = [c for c in POST_FEATS if c not in _NON_COMPUTED_COLS]
    f = {k: np.zeros(n, dtype=np.float32) for k in feat_names}
    usual_10 = np.full(n, np.nan, dtype=np.float64)
    hist_posts = np.zeros(n, dtype=np.int32)

    for _, idx in df.groupby("creator_id", sort=False).indices.items():
        if not is_q[idx].any():
            continue
        t_c, v_c, lv_c = ts_sec[idx], views[idx], logv[idx]
        d_c, ld_c, s_c = dur[idx], logd[idx], ish[idx]
        dw_c, hr_c, bk_c = dw_arr[idx], hr_arr[idx], bk_arr[idx]
        q_c = is_q[idx]
        m = len(idx)

        end_pos = np.searchsorted(t_c, t_c - LAG_SEC, side="right")
        p7 = np.searchsorted(t_c, t_c - 7 * 86400, side="left")
        p14 = np.searchsorted(t_c, t_c - 14 * 86400, side="left")
        p30 = np.searchsorted(t_c, t_c - 30 * 86400, side="left")
        p90 = np.searchsorted(t_c, t_c - 90 * 86400, side="left")
        p180 = np.searchsorted(t_c, t_c - 180 * 86400, side="left")
        cs_lv = np.concatenate(([0.0], np.cumsum(lv_c)))
        cs_lv2 = np.concatenate(([0.0], np.cumsum(lv_c * lv_c)))
        cs_sh = np.concatenate(([0.0], np.cumsum(s_c)))

        ew_fast = np.empty(m, dtype=np.float64)
        ew_slow = np.empty(m, dtype=np.float64)
        ew_fast[0] = ew_slow[0] = lv_c[0]
        for j in range(1, m):
            ew_fast[j] = 0.4 * lv_c[j] + 0.6 * ew_fast[j - 1]
            ew_slow[j] = 0.15 * lv_c[j] + 0.85 * ew_slow[j - 1]

        y_past_c = np.full(m, np.nan, dtype=np.float64)
        for j in range(m):
            ej = int(end_pos[j])
            if ej >= 10:
                y_past_c[j] = math.log((v_c[j] + 1.0) / (float(np.median(v_c[ej - 10 : ej])) + 1.0))

        sh_lv: list[float] = []
        lg_lv: list[float] = []
        sh_last_t = lg_last_t = -1.0
        sh_ew = lg_ew = None
        bk_lv: list[list[float]] = [[] for _ in range(6)]
        dow_lv: list[list[float]] = [[] for _ in range(7)]
        ptr = 0

        for k in range(m):
            if not q_c[k]:
                continue
            e = int(end_pos[k])
            if e < 10:
                continue
            gi = int(idx[k])
            hist_posts[gi] = e
            u10 = float(np.median(v_c[e - 10 : e]))
            usual_10[gi] = u10
            lu10 = math.log1p(u10)

            while ptr < e:
                plv = float(lv_c[ptr])
                if s_c[ptr] >= 0.5:
                    sh_lv.append(plv)
                    sh_last_t = t_c[ptr]
                    sh_ew = plv if sh_ew is None else (0.25 * plv + 0.75 * sh_ew)
                else:
                    lg_lv.append(plv)
                    lg_last_t = t_c[ptr]
                    lg_ew = plv if lg_ew is None else (0.25 * plv + 0.75 * lg_ew)
                bk_lv[int(bk_c[ptr])].append(plv)
                dow_lv[int(dw_c[ptr])].append(plv)
                ptr += 1

            if max_hist_override is not None:
                vs = max(0, e - max_hist_override)
                vis_v, vis_lv, vis_d, vis_s = v_c[vs:e], lv_c[vs:e], d_c[vs:e], s_c[vs:e]
                lb = math.log1p(float(np.median(vis_v)))
                f["log_hist_posts"][gi] = math.log1p(len(vis_v))
                f["log_usual_10"][gi], f["log_mean_10"][gi] = lb, float(np.mean(vis_lv))
                f["r_last1_vs_10"][gi] = float(vis_lv[-1] - lb)
                f["r_last2_vs_10"][gi] = float(np.median(vis_lv[-2:]) - lb)
                f["r_mean10_vs_med10"][gi] = float(np.mean(vis_lv) - lb)
                q10, q25, q75, q90 = np.percentile(vis_lv, [10, 25, 75, 90])
                f["std_log_10"][gi], f["iqr_log_10"][gi] = float(np.std(vis_lv)), float(q75 - q25)
                f["q10_rel_10"][gi], f["q25_rel_10"][gi] = float(q10 - lb), float(q25 - lb)
                f["q75_rel_10"][gi], f["q90_rel_10"][gi] = float(q75 - lb), float(q90 - lb)
                f["min_log_10"][gi], f["max_log_10"][gi] = float(np.min(vis_lv) - lb), float(np.max(vis_lv) - lb)
                f["range_log_10"][gi] = float(np.max(vis_lv) - np.min(vis_lv))
                f["std_log_20"][gi], f["iqr_log_20"][gi] = f["std_log_10"][gi], f["iqr_log_10"][gi]
                f["q10_rel_20"][gi], f["q90_rel_20"][gi] = f["q10_rel_10"][gi], f["q90_rel_10"][gi]
                f["trend_slope_10"][gi] = float(vis_lv[-1] - vis_lv[0]) if len(vis_lv) >= 2 else 0.0
                f["log_days_since_allowed"][gi] = math.log1p(max(0.0, (t_c[k] - t_c[e - 1]) / 86400.0))
                f["log_days_since_prev"][gi] = math.log1p(max(0.0, (t_c[k] - t_c[k - 1]) / 86400.0)) if k > 0 else 0.0
                f["posts_7d"][gi], f["posts_14d"][gi] = float(k - p7[k]), float(k - p14[k])
                f["posts_30d"][gi], f["posts_90d"][gi], f["posts_180d"][gi] = float(k - p30[k]), float(k - p90[k]), float(k - p180[k])
                f["past_short_share_10"][gi] = f["past_short_share_30"][gi] = f["past_short_share_all"][gi] = float(np.mean(vis_s))
                f["is_same_fmt_as_last"][gi] = 1.0 if s_c[k] == vis_s[-1] else 0.0
                f["is_same_fmt_as_prev"][gi] = 1.0 if (k > 0 and s_c[k] == s_c[k - 1]) else 0.0
                f["dur_vs_past_med_dur"][gi] = math.log((d_c[k] + 1.0) / (float(np.median(vis_d)) + 1.0))
                f["dur_vs_prev_dur"][gi] = math.log((d_c[k] + 1.0) / (d_c[k - 1] + 1.0)) if k > 0 else 0.0
                sh3, lg3 = vis_lv[vis_s >= 0.5], vis_lv[vis_s < 0.5]
                sr = float(np.median(sh3) - lb) if len(sh3) > 0 else 0.0
                lr = float(np.median(lg3) - lb) if len(lg3) > 0 else 0.0
                f["past_short_ratio"][gi], f["past_long_ratio"][gi] = sr, lr
                is_s = s_c[k] >= 0.5
                cnt_f = len(sh3) if is_s else len(lg3)
                raw_r = sr if is_s else lr
                f["fmt_count_this"][gi], f["fmt_share_this"][gi] = float(cnt_f), float(cnt_f / len(vis_v))
                f["fmt_ratio_raw"][gi] = raw_r if cnt_f > 0 else 0.0
                f["fmt_ratio_shrunk"][gi] = (raw_r * cnt_f / (cnt_f + 3.0)) if cnt_f > 0 else 0.0
                f["has_fmt_hist"][gi] = 1.0 if cnt_f > 0 else 0.0
                continue

            lv10 = lv_c[e - 10 : e]
            s15, s20, s30, s50, s100 = max(0, e - 15), max(0, e - 20), max(0, e - 30), max(0, e - 50), max(0, e - 100)
            lv20 = lv_c[s20:e]
            mean10 = float(np.mean(lv10))
            mean_all = float(cs_lv[e] / e)
            var_all = max(0.0, float(cs_lv2[e] / e) - mean_all * mean_all)
            sv10 = np.sort(lv10)

            f["log_hist_posts"][gi], f["log_usual_10"][gi], f["log_mean_10"][gi] = math.log1p(e), lu10, mean10
            f["r_last1_vs_10"][gi] = float(lv_c[e - 1] - lu10)
            f["r_last2_vs_10"][gi] = float(math.log1p(float(np.median(v_c[e - 2 : e]))) - lu10)
            f["r_last3_vs_10"][gi] = float(math.log1p(float(np.median(v_c[e - 3 : e]))) - lu10)
            f["r_med5_vs_10"][gi] = float(math.log1p(float(np.median(v_c[e - 5 : e]))) - lu10)
            f["r_mean10_vs_med10"][gi] = mean10 - lu10
            f["r_trim10_vs_med10"][gi] = float(np.mean(sv10[1:-1]) - lu10)
            f["r_med15_vs_10"][gi] = float(math.log1p(float(np.median(v_c[s15:e]))) - lu10)
            f["r_med20_vs_10"][gi] = float(math.log1p(float(np.median(v_c[s20:e]))) - lu10)
            f["r_med30_vs_10"][gi] = float(math.log1p(float(np.median(v_c[s30:e]))) - lu10)
            f["r_med50_vs_10"][gi] = float(math.log1p(float(np.median(v_c[s50:e]))) - lu10)
            f["r_med100_vs_10"][gi] = float(math.log1p(float(np.median(v_c[s100:e]))) - lu10)
            f["r_mean_all_vs_10"][gi] = mean_all - lu10
            f["r_med_all_vs_10"][gi] = float(math.log1p(float(np.median(v_c[:e]))) - lu10)
            f["r_ewma_fast_vs_10"][gi] = float(ew_fast[e - 1] - lu10)
            f["r_ewma_slow_vs_10"][gi] = float(ew_slow[e - 1] - lu10)
            f["r_ewma_diff"][gi] = float(ew_fast[e - 1] - ew_slow[e - 1])

            yp = y_past_c[:e]
            vyp = yp[~np.isnan(yp)]
            if len(vyp) > 0:
                f["past_y_mean_10"][gi] = float(np.mean(vyp[-10:]))
                f["past_y_med_10"][gi] = float(np.median(vyp[-10:]))
                f["past_y_mean_20"][gi] = float(np.mean(vyp[-20:]))
                f["past_y_std_20"][gi] = float(np.std(vyp[-20:]))
                f["past_y_mean_all"][gi] = float(np.mean(vyp))

            q10, q25, q75, q90 = np.percentile(lv10, [10, 25, 75, 90])
            f["std_log_10"][gi], f["iqr_log_10"][gi] = float(np.std(lv10)), float(q75 - q25)
            f["q10_rel_10"][gi], f["q25_rel_10"][gi] = float(q10 - lu10), float(q25 - lu10)
            f["q75_rel_10"][gi], f["q90_rel_10"][gi] = float(q75 - lu10), float(q90 - lu10)
            f["min_log_10"][gi], f["max_log_10"][gi] = float(sv10[0] - lu10), float(sv10[-1] - lu10)
            f["range_log_10"][gi] = float(sv10[-1] - sv10[0])

            q10_20, q25_20, q75_20, q90_20 = np.percentile(lv20, [10, 25, 75, 90])
            f["std_log_20"][gi], f["iqr_log_20"][gi] = float(np.std(lv20)), float(q75_20 - q25_20)
            f["q10_rel_20"][gi], f["q90_rel_20"][gi] = float(q10_20 - lu10), float(q90_20 - lu10)
            f["skew_20"][gi] = float(np.mean(lv20) - np.median(lv20))
            f["frac_above_u10_10"][gi] = float(np.mean(lv10 > lu10))
            f["frac_above_2x_20"][gi] = float(np.mean(lv20 > (lu10 + 0.6931)))
            f["frac_below_half_20"][gi] = float(np.mean(lv20 < (lu10 - 0.6931)))
            f["std_log_all"][gi] = math.sqrt(var_all)
            f["trend_slope_10"][gi] = float(np.mean(lv10[5:]) - np.mean(lv10[:5]))
            h20 = len(lv20) // 2
            f["trend_slope_20"][gi] = float(np.mean(lv20[h20:]) - np.mean(lv20[:h20])) if h20 >= 1 else 0.0

            ds_allow = max(0.0, (t_c[k] - t_c[e - 1]) / 86400.0)
            ds_prev = max(0.0, (t_c[k] - t_c[k - 1]) / 86400.0) if k > 0 else 0.0
            gaps = np.diff(t_c[max(0, e - 15) : e]) / 86400.0
            med_gap = float(np.median(gaps)) if len(gaps) > 0 else 1.0
            f["log_days_since_allowed"][gi] = math.log1p(ds_allow)
            f["log_days_since_prev"][gi] = math.log1p(ds_prev)
            f["gap_vs_med_gap"][gi] = math.log((ds_prev + 0.25) / (med_gap + 0.25))
            f["past_med_gap_days"][gi] = math.log1p(max(0.0, med_gap))
            f["past_gap_std"][gi] = float(np.std(np.log1p(np.maximum(0.0, gaps)))) if len(gaps) > 0 else 0.0

            p30_cnt, p90_cnt = float(k - p30[k]), float(k - p90[k])
            f["posts_7d"][gi], f["posts_14d"][gi] = float(k - p7[k]), float(k - p14[k])
            f["posts_30d"][gi], f["posts_90d"][gi], f["posts_180d"][gi] = p30_cnt, p90_cnt, float(k - p180[k])
            f["cadence_accel_30_90"][gi] = math.log((p30_cnt + 1.0) / (p90_cnt / 3.0 + 1.0))

            med_hr = float(np.median(hr_c[max(0, e - 20) : e]))
            hd = abs(float(hr_c[k]) - med_hr)
            f["hour_diff_from_med"][gi] = min(hd, 24.0 - hd)

            dlv = dow_lv[int(dw_c[k])]
            ndw = len(dlv)
            f["past_dow_count"][gi] = math.log1p(ndw)
            if ndw > 0:
                f["past_dow_ratio"][gi] = float((np.median(dlv[-15:]) - lu10) * ndw / (ndw + 5.0))

            f["past_short_share_10"][gi] = float(np.mean(s_c[e - 10 : e]))
            f["past_short_share_30"][gi] = float(np.mean(s_c[s30:e]))
            f["past_short_share_all"][gi] = float(cs_sh[e] / e)
            sh_r = float(np.median(sh_lv[-30:]) - lu10) if sh_lv else 0.0
            lg_r = float(np.median(lg_lv[-30:]) - lu10) if lg_lv else 0.0
            f["past_short_ratio"][gi], f["past_long_ratio"][gi] = sh_r, lg_r
            f["past_short_std"][gi] = float(np.std(sh_lv[-30:])) if len(sh_lv) >= 2 else 0.0
            f["past_long_std"][gi] = float(np.std(lg_lv[-30:])) if len(lg_lv) >= 2 else 0.0
            f["past_short_vs_long_gap"][gi] = (sh_r - lg_r) if (sh_lv and lg_lv) else 0.0

            is_s = s_c[k] >= 0.5
            f["is_same_fmt_as_last"][gi] = 1.0 if s_c[k] == s_c[e - 1] else 0.0
            f["is_same_fmt_as_prev"][gi] = 1.0 if (k > 0 and s_c[k] == s_c[k - 1]) else 0.0
            last_same_t = sh_last_t if is_s else lg_last_t
            f["fmt_recency_days"][gi] = math.log1p(max(0.0, (t_c[k] - last_same_t) / 86400.0)) if last_same_t >= 0 else 6.0

            ld_hist = ld_c[s20:e]
            f["dur_vs_past_med_dur"][gi] = math.log((d_c[k] + 1.0) / (float(np.median(d_c[e - 10 : e])) + 1.0))
            f["dur_vs_prev_dur"][gi] = math.log((d_c[k] + 1.0) / (d_c[k - 1] + 1.0)) if k > 0 else 0.0
            f["dur_log_zscore"][gi] = float((ld_c[k] - np.mean(ld_hist)) / (np.std(ld_hist) + 0.25))

            flv = sh_lv if is_s else lg_lv
            few = sh_ew if is_s else lg_ew
            nf = len(flv)
            f["fmt_count_this"][gi], f["fmt_share_this"][gi] = math.log1p(nf), float(nf / e)
            if nf > 0:
                f["has_fmt_hist"][gi] = 1.0
                r_raw = float(np.median(flv[-30:]) - lu10)
                f["fmt_ratio_raw"][gi] = r_raw
                f["fmt_ratio_shrunk"][gi] = r_raw * nf / (nf + 5.0)
                f["fmt_med5_ratio"][gi] = float(np.median(flv[-5:]) - lu10) * min(nf, 5) / (min(nf, 5) + 3.0)
                f["fmt_med10_ratio"][gi] = float(np.median(flv[-10:]) - lu10) * min(nf, 10) / (min(nf, 10) + 4.0)
                f["fmt_med30_ratio"][gi] = r_raw
                f["fmt_ewma_ratio"][gi] = float(few - lu10) * nf / (nf + 5.0)
                f["fmt_std"][gi] = float(np.std(flv[-30:])) if nf >= 2 else 0.0
                fq10, fq25, fq75, fq90 = np.percentile(flv[-30:], [10, 25, 75, 90])
                f["fmt_q10_rel"][gi], f["fmt_q90_rel"][gi] = float(fq10 - lu10), float(fq90 - lu10)
                f["fmt_iqr"][gi] = float(fq75 - fq25)

            blv = bk_lv[int(bk_c[k])]
            nbk = len(blv)
            f["dur_bk_count"][gi] = math.log1p(nbk)
            if nbk > 0:
                f["dur_bk_ratio_shrunk"][gi] = float((np.median(blv[-25:]) - lu10) * nbk / (nbk + 5.0))
                f["dur_bk_std"][gi] = float(np.std(blv[-25:])) if nbk >= 2 else 0.0

    mask = (hist_posts >= 10) & is_q
    if not mask.any():
        return pd.DataFrame()

    keep_meta = [c for c in ["post_id", "creator_id", "published_at", "views", "duration_second", "is_short", "split", "is_unseen"] if c in df.columns]
    base = df.loc[mask, keep_meta].reset_index(drop=True)
    dt = base["published_at"]
    dow = dt.dt.day_of_week.to_numpy(dtype=np.float32)
    hr = dt.dt.hour.to_numpy(dtype=np.float32)
    mo = dt.dt.month.to_numpy(dtype=np.float32)
    u10_m = usual_10[mask]

    extra: dict[str, Any] = {
        "hist_posts": hist_posts[mask],
        "usual_result": u10_m,
        "y": np.log((base["views"].to_numpy() + 1.0) / (u10_m + 1.0)).astype(np.float32),
        "log_duration": np.log1p(base["duration_second"].to_numpy()).astype(np.float32),
        "dow_sin": np.sin(2 * math.pi * dow / 7.0),
        "dow_cos": np.cos(2 * math.pi * dow / 7.0),
        "hour_sin": np.sin(2 * math.pi * hr / 24.0),
        "hour_cos": np.cos(2 * math.pi * hr / 24.0),
        "month_sin": np.sin(2 * math.pi * (mo - 1.0) / 12.0),
        "month_cos": np.cos(2 * math.pi * (mo - 1.0) / 12.0),
    }
    for k, arr in f.items():
        extra[k] = arr[mask]
    for k, arr in _title_features(df.loc[mask, "title"].tolist()).items():
        extra[k] = arr

    return pd.concat([base, pd.DataFrame(extra)], axis=1)


def fit_point_and_range(tr: pd.DataFrame, feats: list[str], n_estimators: int) -> dict[str, Any]:
    """Fit 2-seed bagged LightGBM L1 + quantile q10/q90 + CQR delta from last 10% of train."""
    X_tr, y_tr = tr[feats].to_numpy(dtype=np.float32), tr["y"].to_numpy(dtype=np.float32)
    point_models = []
    for seed in (101, 1101):
        m = lgb.LGBMRegressor(
            objective="regression_l1", n_estimators=n_estimators, learning_rate=0.025,
            num_leaves=127, min_child_samples=200, subsample=0.75, subsample_freq=1,
            colsample_bytree=0.55, reg_alpha=3.0, reg_lambda=25.0,
            n_jobs=-1, random_state=seed, verbose=-1,
        )
        m.fit(X_tr, y_tr)
        point_models.append(m)

    q_params = dict(
        objective="quantile", n_estimators=600, learning_rate=0.035,
        num_leaves=63, min_child_samples=150, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.65, reg_alpha=2.0, reg_lambda=15.0,
        n_jobs=-1, random_state=42, verbose=-1,
    )
    t_cut = tr["published_at"].quantile(0.90)
    tr_fit, tr_cal = tr[tr["published_at"] <= t_cut], tr[tr["published_at"] > t_cut]
    q10_c = lgb.LGBMRegressor(alpha=0.10, **q_params).fit(tr_fit[feats].to_numpy(dtype=np.float32), tr_fit["y"].to_numpy(dtype=np.float32))
    q90_c = lgb.LGBMRegressor(alpha=0.90, **q_params).fit(tr_fit[feats].to_numpy(dtype=np.float32), tr_fit["y"].to_numpy(dtype=np.float32))
    cal_y = tr_cal["y"].to_numpy(dtype=np.float32)
    scores = np.maximum(q10_c.predict(tr_cal[feats].to_numpy(dtype=np.float32)) - cal_y,
                        cal_y - q90_c.predict(tr_cal[feats].to_numpy(dtype=np.float32)))
    delta = float(np.quantile(scores, min(1.0, math.ceil(0.80 * (len(scores) + 1)) / len(scores))))

    q10 = lgb.LGBMRegressor(alpha=0.10, **q_params).fit(X_tr, y_tr)
    q90 = lgb.LGBMRegressor(alpha=0.90, **q_params).fit(X_tr, y_tr)
    return {"point_models": point_models, "q10": q10, "q90": q90, "delta": delta, "features": list(feats)}


def _predict_bundle(bundle: dict[str, Any], feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    X = feat_df[bundle["features"]].to_numpy(dtype=np.float32)
    mid = sum(m.predict(X) for m in bundle["point_models"]) / len(bundle["point_models"])
    lo_r, hi_r = bundle["q10"].predict(X), bundle["q90"].predict(X)
    d = float(bundle["delta"])
    lo = np.minimum(lo_r, hi_r) - d
    hi = np.maximum(lo_r, hi_r) + d
    # Guarantee monotonic log_low <= log_mid <= log_high
    lo = np.minimum(lo, mid)
    hi = np.maximum(hi, mid)
    return lo.astype(np.float64), mid.astype(np.float64), hi.astype(np.float64)


def load_artifacts(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing frozen Influencer Intel models at {path}. Run `python ml/influencer.py` first.")
    return joblib.load(path)


def predict_creators(posts: pd.DataFrame | Iterable[dict[str, Any]], as_of: Any) -> pd.DataFrame:
    """
    Exact Team Plan (p. 8-9) Python contract:
        predict_creators(posts, as_of)
        -> DataFrame(['creator_id', 'usual_result', 'log_low', 'log_mid', 'log_high', 'history_posts'])

    Strictly excludes `published_at >= as_of`; all view-based features and `usual_result`
    strictly use `published_at <= as_of - 7 days`. Never caches by `post_id` or uses `followers`.
    """
    cols_out = ["creator_id", "usual_result", "log_low", "log_mid", "log_high", "history_posts"]
    cutoff = _to_utc_ts(as_of)
    df = _normalize_posts(posts)
    if df.empty:
        return pd.DataFrame(columns=cols_out)
    df = df.loc[df["published_at"] < cutoff].copy()
    if df.empty:
        return pd.DataFrame(columns=cols_out)

    # Append 1 dummy query row per creator at `as_of` (no views read; no future title/duration)
    cids = sorted(df["creator_id"].unique().tolist())
    q_rows = pd.DataFrame({
        "post_id": [f"__query__{c}" for c in cids],
        "creator_id": cids,
        "published_at": [cutoff] * len(cids),
        "views": np.zeros(len(cids), dtype=np.float64),
        "duration_second": np.zeros(len(cids), dtype=np.float64),
        "is_short": np.zeros(len(cids), dtype=np.float32),
        "title": [""] * len(cids),
    })
    keep_cols = ["post_id", "creator_id", "published_at", "views", "duration_second", "is_short", "title"]
    comb = pd.concat([df[keep_cols], q_rows], ignore_index=True)
    q_mask = np.zeros(len(comb), dtype=bool)
    q_mask[len(df):] = True

    feat_df = build_features(comb, query_mask=q_mask)
    if feat_df.empty:
        return pd.DataFrame(columns=cols_out)

    bundle = load_artifacts()["creators"]
    lo, mid, hi = _predict_bundle(bundle, feat_df)
    usual = np.nan_to_num(feat_df["usual_result"].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mid = np.nan_to_num(mid, nan=0.0, posinf=0.0, neginf=0.0)
    lo = np.minimum(np.nan_to_num(lo, nan=0.0, posinf=0.0, neginf=0.0), mid)
    hi = np.maximum(np.nan_to_num(hi, nan=0.0, posinf=0.0, neginf=0.0), mid)
    hist_cnt = np.maximum(0, feat_df["hist_posts"].to_numpy(dtype=np.int64))
    return pd.DataFrame({
        "creator_id": feat_df["creator_id"].astype(str),
        "usual_result": usual,
        "log_low": lo,
        "log_mid": mid,
        "log_high": hi,
        "history_posts": hist_cnt,
    }).sort_values("creator_id").reset_index(drop=True)


def predict_posts(posts: pd.DataFrame | Iterable[dict[str, Any]], as_of: Any) -> pd.DataFrame:
    """
    Post-level contract function (Team Plan p. 9):
        predict_posts(posts, as_of)
        -> DataFrame(['post_id', 'creator_id', 'published_at', 'usual_result', 'log_low', 'log_mid', 'log_high', 'history_posts'])

    Strictly excludes `published_at >= as_of`; each post's view-based features use only
    posts with `published_at <= post.published_at - 7 days`.
    """
    cols_out = ["post_id", "creator_id", "published_at", "usual_result", "log_low", "log_mid", "log_high", "history_posts"]
    cutoff = _to_utc_ts(as_of)
    df = _normalize_posts(posts)
    if df.empty:
        return pd.DataFrame(columns=cols_out)
    df = df.loc[df["published_at"] < cutoff].copy()
    if df.empty:
        return pd.DataFrame(columns=cols_out)

    feat_df = build_features(df)
    if feat_df.empty:
        return pd.DataFrame(columns=cols_out)

    bundle = load_artifacts()["posts"]
    lo, mid, hi = _predict_bundle(bundle, feat_df)
    return pd.DataFrame({
        "post_id": feat_df["post_id"].astype(str),
        "creator_id": feat_df["creator_id"].astype(str),
        "published_at": feat_df["published_at"],
        "usual_result": feat_df["usual_result"].astype(np.float64),
        "log_low": lo,
        "log_mid": mid,
        "log_high": hi,
        "history_posts": feat_df["hist_posts"].astype(np.int64),
    }).sort_values(["creator_id", "published_at", "post_id"]).reset_index(drop=True)


def bootstrap_ci_mae(y: np.ndarray, pred: np.ndarray, creator_ids: np.ndarray, n_boot: int = 1000) -> tuple[float, float, float, float]:
    """PS p.16: 1,000-draw creator-level bootstrap 95% CI for MAE improvement over usual=0."""
    imp = np.abs(y) - np.abs(y - pred)
    grp = pd.DataFrame({"c": creator_ids, "imp": imp}).groupby("c", sort=False)["imp"].agg(["sum", "count"])
    sums, cnts = grp["sum"].to_numpy(dtype=np.float64), grp["count"].to_numpy(dtype=np.float64)
    idx = np.random.default_rng(42).integers(0, len(sums), size=(n_boot, len(sums)))
    boot = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(np.abs(y - pred).mean()), float(imp.mean()), float(lo), float(hi)


def _report_bundle(name: str, bundle: dict[str, Any], tr: pd.DataFrame, ts: pd.DataFrame, tu: pd.DataFrame, tu3: pd.DataFrame) -> None:
    base_lo, base_hi = float(np.quantile(tr["y"], 0.10)), float(np.quantile(tr["y"], 0.90))
    base_w = base_hi - base_lo
    print(f"\n=== {name} ({len(bundle['features'])} features, 2-seed LightGBM L1) ===")
    for label, df in [("tuning_seen", ts), ("tuning_unseen", tu), ("tuning_unseen_3post", tu3)]:
        y = df["y"].to_numpy(dtype=np.float32)
        _, mid, _ = _predict_bundle(bundle, df)
        mae, imp, ci_lo, ci_hi = bootstrap_ci_mae(y, mid, df["creator_id"].to_numpy())
        win = "CLEAR WIN" if ci_lo > 0 else "no clear win"
        print(f"  {label:<20} MAE={mae:.4f} (base={np.abs(y).mean():.4f}, imp={imp:+.4f}, 95%CI=[{ci_lo:+.4f},{ci_hi:+.4f}]) {win}")
    for label, df in [("tuning_seen", ts), ("tuning_unseen", tu)]:
        y = df["y"].to_numpy(dtype=np.float32)
        lo, _, hi = _predict_bundle(bundle, df)
        cov = float(np.mean((y >= lo) & (y <= hi))) * 100.0
        w = float(np.mean(hi - lo))
        print(f"  80% range {label:<13} cov={cov:5.2f}%  width={w:.4f} (base={base_w:.4f}, CQR delta={bundle['delta']:+.4f})")


def main():
    cols = ["post_id", "creator_id", "published_at", "title", "views", "duration_second", "is_short", "split", "is_unseen"]
    raw = pd.read_parquet(POSTS_PATH, columns=cols)
    pre = raw[raw["split"].isin(["train", "tuning"])].copy()
    print(f"Loaded pretest ONLY: {len(pre):,} rows | splits={pre['split'].value_counts().to_dict()}")

    df = build_features(pre)
    df_u3 = build_features(pre[pre["is_unseen"]].copy(), max_hist_override=3)

    tr = df[(df["split"] == "train") & (~df["is_unseen"])].reset_index(drop=True)
    ts = df[(df["split"] == "tuning") & (~df["is_unseen"])].reset_index(drop=True)
    tu = df[(df["split"] == "tuning") & (df["is_unseen"])].reset_index(drop=True)
    tu3 = df_u3[df_u3["split"] == "tuning"].reset_index(drop=True)

    b_creators = fit_point_and_range(tr, HIST_FEATS, 450)
    b_posts = fit_point_and_range(tr, POST_FEATS, 900)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"creators": b_creators, "posts": b_posts, "train_end": "2026-08-06"}, MODEL_PATH, compress=3)
    print(f"Saved frozen artifacts: {MODEL_PATH} ({MODEL_PATH.stat().st_size / (1024 ** 2):.2f} MB)")

    _report_bundle("1) predict_creators (history-only)", b_creators, tr, ts, tu, tu3)
    _report_bundle("2) predict_posts (+duration buckets/format/title)", b_posts, tr, ts, tu, tu3)


if __name__ == "__main__":
    main()
