from __future__ import annotations

import math
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any


# Frozen similarity thresholds for brief fit (calibrated on pretest tuning data;
# random title-pair cosine p95 = 0.369, Sunscreen precision at 0.42 = 92.1%)
DEFAULT_FIT_THRESHOLD = 0.42
DEFAULT_AVOID_THRESHOLD = 0.48
_TFIDF_FIT_THRESHOLD = 0.10
_TFIDF_AVOID_THRESHOLD = 0.28

# Frozen clean train_seen (< 2026-08-07, n=671-672) reference quantiles for
# batch-independent calibration (zero tuning/final_test leakage, zero forced rejects)
_FIXED_REF_QUANTILES: dict[str, list[tuple[float, float]]] = {
    "spike": [
        (0.00, -2.9145), (0.10, -0.8934), (0.25, -0.4567), (0.50, -0.0471),
        (0.70, 0.3340), (0.80, 0.6126), (0.85, 0.8431), (0.90, 1.1108),
        (0.93, 1.3897), (0.95, 1.6193), (0.97, 2.0381), (0.99, 2.7019), (1.00, 4.0811),
    ],
    "gap": [
        (0.00, 0.5486), (0.10, 0.9114), (0.25, 1.2379), (0.50, 1.8396),
        (0.70, 2.9327), (0.80, 4.0777), (0.85, 4.8150), (0.90, 5.7970),
        (0.93, 6.3681), (0.95, 7.1514), (0.97, 8.3798), (0.99, 9.9796), (1.00, 11.7921),
    ],
    "topic": [
        (0.00, -1.8617), (0.10, -1.4351), (0.25, -1.2105), (0.50, -0.8888),
        (0.70, -0.4693), (0.80, -0.1597), (0.85, 0.0362), (0.90, 0.2782),
        (0.93, 0.5052), (0.95, 0.7589), (0.97, 1.1168), (0.99, 2.0062), (1.00, 5.3403),
    ],
}

# Common stopwords for the dependency-free TF-IDF fallback
_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "her", "his", "how", "i", "in", "is", "it", "its",
    "just", "like", "me", "my", "new", "no", "not", "of", "on", "or", "our",
    "out", "part", "s", "she", "shorts", "short", "so", "t", "that", "the",
    "their", "them", "they", "this", "to", "up", "us", "video", "vlog", "vs",
    "was", "we", "were", "what", "when", "who", "why", "will", "with", "you",
    "your", "ep", "episode", "official", "full", "day", "days", "ft", "feat",
    "viral", "trending", "best", "top", "2024", "2025", "2026",
})

_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_MINILM_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_EMBED_MODEL: Any | None = None
_EMBED_UNAVAILABLE = False


def _get_embed_model() -> Any | None:
    """Return a cached multilingual MiniLM encoder, or None if unavailable.

    Reuses an already-loaded encoder inside the bridge process when present
    to avoid duplicating model weights in RAM.
    """
    global _EMBED_MODEL, _EMBED_UNAVAILABLE
    if _EMBED_MODEL is not None:
        return _EMBED_MODEL
    if _EMBED_UNAVAILABLE:
        return None

    tm = sys.modules.get("ml.topics.topic_mapper")
    if tm is not None:
        cached = getattr(tm, "_MATCHER_CACHE", None)
        if cached is not None and hasattr(cached, "model"):
            _EMBED_MODEL = cached.model
            return _EMBED_MODEL
        get_m = getattr(tm, "_get_matcher", None)
        if callable(get_m):
            try:
                m = get_m()
                if m is not None and hasattr(m, "model"):
                    _EMBED_MODEL = m.model
                    return _EMBED_MODEL
            except Exception:
                pass

    try:
        from sentence_transformers import SentenceTransformer

        try:
            _EMBED_MODEL = SentenceTransformer(_MINILM_MODEL_NAME, local_files_only=True)
        except Exception:
            _EMBED_MODEL = SentenceTransformer(_MINILM_MODEL_NAME)
        return _EMBED_MODEL
    except Exception:
        _EMBED_UNAVAILABLE = True
        return None


def _encode_texts(texts: Sequence[str], batch_size: int = 128) -> Any | None:
    """Encode texts to L2-normalized numpy embeddings, or None if unavailable."""
    if not texts:
        return None
    model = _get_embed_model()
    if model is None:
        return None
    try:
        import numpy as np

        embs = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embs, dtype=np.float32)
    except Exception:
        return None


def _parse_ts(value: object) -> datetime | None:
    """Parse ISO strings, YYYY-MM-DD dates, or datetime objects into UTC."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    if not text or text.lower() in {"nan", "nat", "none", "null"}:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        if len(text) >= 10:
            try:
                dt = datetime.fromisoformat(text[:10])
            except ValueError:
                return None
        else:
            return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _safe_float(value: object) -> float | None:
    """Convert value to finite float, returning None for NaN/inf/missing."""
    if value is None:
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _clean_text(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _median(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (q / 100.0) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo]) * (1.0 - frac) + float(s[hi]) * frac


def _coerce_records(posts: object) -> list[Mapping[str, object]]:
    """Accept pandas DataFrame or any iterable of mapping rows."""
    if posts is None:
        return []
    if hasattr(posts, "to_dict") and hasattr(posts, "columns"):
        return posts.to_dict(orient="records")  # type: ignore[no-any-return]
    return list(posts)  # type: ignore[arg-type]


def _clamp01(x: float) -> float:
    if math.isnan(x) or math.isinf(x):
        return 0.0
    return max(0.0, min(1.0, float(x)))


def _ref_percentile(check: str, value: float) -> float:
    """Map raw check score to a batch-independent percentile in [0, 1] using
    frozen train_seen reference quantiles (monotone linear interpolation)."""
    table = _FIXED_REF_QUANTILES.get(check)
    if not table or math.isnan(value) or math.isinf(value):
        return 0.0
    if value <= table[0][1]:
        return 0.0
    for (p0, v0), (p1, v1) in zip(table, table[1:]):
        if value <= v1:
            if v1 <= v0:
                return p1
            return p0 + (value - v0) / (v1 - v0) * (p1 - p0)
    # Slight smooth overshoot above p100 preserves strict ordering in extreme tail
    return 1.0


def _ref_pct_to_trust(worst_ref_p: float) -> float:
    """Map batch-independent worst reference percentile [0, 1] to trust [0.05, 0.99].

    Aligned with backend/config.yaml (reject_below=0.4, borderline_below=0.7)
    without forcing rejections on clean cohorts:
      - p <= 0.85  -> trust in [0.72, 0.99]
      - 0.85..0.94 -> trust in [0.42, 0.72)
      - p > 0.94   -> trust in [0.05, 0.42)
    """
    r = _clamp01(worst_ref_p)
    if r <= 0.85:
        t = 0.99 - (r / 0.85) * 0.27
    elif r <= 0.94:
        t = 0.72 - ((r - 0.85) / 0.09) * 0.30
    else:
        t = 0.42 - ((r - 0.94) / 0.06) * 0.37
    return round(max(0.05, min(0.99, t)), 4)


def _tokenize(text: str) -> list[str]:
    low = text.lower()
    return [
        tok for tok in _TOKEN_RE.findall(low)
        if len(tok) >= 2 and tok not in _STOPWORDS and not tok.isdigit()
    ]


def _char_ngrams(text: str, n: int = 4) -> list[str]:
    low = re.sub(r"\s+", " ", text.lower()).strip()
    if len(low) < n:
        return [low] if low else []
    padded = f" {low} "
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def _tfidf_cosine_groups(
    group_a: Sequence[str],
    group_b: Sequence[str],
    use_char_ngrams: bool = True,
) -> float:
    """Compute TF-IDF cosine similarity between two groups of texts."""
    if not group_a or not group_b:
        return 0.0

    def feat(t: str) -> list[str]:
        toks = _tokenize(t)
        if use_char_ngrams:
            toks = toks + [f"c:{g}" for g in _char_ngrams(t, 4)]
        return toks

    docs_a = [d for d in (feat(t) for t in group_a) if d]
    docs_b = [d for d in (feat(t) for t in group_b) if d]
    if not docs_a or not docs_b:
        return 0.0

    all_docs = docs_a + docs_b
    n_docs = len(all_docs)
    df: Counter[str] = Counter()
    for d in all_docs:
        for tok in set(d):
            df[tok] += 1

    def to_vec(docs: list[list[str]]) -> dict[str, float]:
        tf: Counter[str] = Counter()
        for d in docs:
            tf.update(d)
        vec: dict[str, float] = {}
        for tok, count in tf.items():
            idf = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
            vec[tok] = (1.0 + math.log(count)) * idf
        return vec

    va = to_vec(docs_a)
    vb = to_vec(docs_b)
    norm_a = math.sqrt(sum(v * v for v in va.values()))
    norm_b = math.sqrt(sum(v * v for v in vb.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    if len(va) > len(vb):
        va, vb = vb, va
    dot = sum(val * vb.get(k, 0.0) for k, val in va.items())
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _is_single_collection_date(rows: Iterable[Mapping[str, object]]) -> bool:
    """Return True when rows share at most one distinct collected_at date."""
    dates: set[str] = set()
    for row in rows:
        dt = _parse_ts(row.get("collected_at"))
        if dt is not None:
            dates.add(dt.date().isoformat())
            if len(dates) > 1:
                return False
    return True


def _mask_lagged_views(
    post: Mapping[str, object],
    ts: datetime,
    cutoff: datetime,
    single_collection_date: bool = False,
) -> dict[str, object]:
    """Return a shallow copy with views masked inside the 7-day lag.

    Matches backend/src/core/snapshot.ts: in single-snapshot exports
    (single_collection_date=True), mask only ts > cutoff - 7 days so
    historical views are retained. In multi-snapshot tables, also mask
    rows whose collected_at >= cutoff.
    """
    out = dict(post)
    lag_cutoff = cutoff - timedelta(days=7)
    if ts > lag_cutoff:
        out["views"] = None
        return out
    if not single_collection_date:
        collected = _parse_ts(post.get("collected_at"))
        if collected is not None and collected >= cutoff:
            out["views"] = None
    return out


def _filter_and_sort_posts(
    posts: Iterable[Mapping[str, object]],
    as_of: str | datetime,
    timestamp_key: str = "published_at",
    mask_7d: bool = False,
) -> tuple[datetime | None, list[tuple[datetime, dict[str, object]]]]:
    cutoff = _parse_ts(as_of)
    if cutoff is None:
        return None, []
    materialized = list(posts)
    single_col = _is_single_collection_date(materialized) if mask_7d else False
    kept: list[tuple[datetime, dict[str, object]]] = []
    for post in materialized:
        ts = _parse_ts(post.get(timestamp_key))
        if ts is None or ts >= cutoff:
            continue
        row = _mask_lagged_views(post, ts, cutoff, single_collection_date=single_col) if mask_7d else dict(post)
        kept.append((ts, row))
    kept.sort(key=lambda item: item[0])
    return cutoff, kept


def filter_posts_as_of(
    posts: Iterable[Mapping[str, object]],
    as_of: str | datetime,
    timestamp_key: str = "published_at",
) -> list[dict[str, object]]:
    """Keep only posts strictly published before the as_of cutoff (UTC)."""
    _, kept = _filter_and_sort_posts(posts, as_of=as_of, timestamp_key=timestamp_key, mask_7d=False)
    return [post for _, post in kept]


def validate_anonymized_creator(record: Mapping[str, object]) -> list[str]:
    """Flag raw PII or leaked handle fields in creator/post auditor inputs."""
    forbidden = ("handle", "email", "phone", "full_name", "raw_url")
    issues: list[str] = []
    for key in forbidden:
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            issues.append(f"leaked_field:{key}")
    if not str(record.get("creator_id") or "").strip():
        issues.append("missing_creator_id")
    return issues


def rolling_median(values: Sequence[float], window: int = 14) -> list[float]:
    """Compute a causal rolling median over prior values (excluding current)."""
    out: list[float] = []
    history: list[float] = []
    for raw in values:
        val = float(raw)
        if not history:
            out.append(val)
        else:
            out.append(_median(history[-window:]))
        history.append(val)
    return out


def detect_view_spikes(
    posts: Sequence[Mapping[str, object]],
    views_key: str = "views",
    timestamp_key: str = "published_at",
    window: int = 14,
    spike_ratio: float = 5.0,
) -> list[str]:
    """Return post IDs whose views spike sharply above their causal rolling median."""
    ordered = sorted(
        (dict(p) for p in posts),
        key=lambda p: _parse_ts(p.get(timestamp_key)) or datetime.min.replace(tzinfo=timezone.utc),
    )
    valid: list[tuple[dict[str, object], float]] = []
    for p in ordered:
        v = _safe_float(p.get(views_key))
        if v is not None and v >= 0.0:
            valid.append((p, v))
    if len(valid) < 2:
        return []
    raw_views = [v for _, v in valid]
    baselines = rolling_median(raw_views, window=window)
    flagged: list[str] = []
    for (post, current), base in zip(valid, baselines):
        if base > 0 and current >= base * spike_ratio:
            flagged.append(str(post.get("post_id") or "unknown_post"))
    return flagged


def detect_posting_bursts(
    posts: Sequence[Mapping[str, object]],
    timestamp_key: str = "published_at",
    min_gap_hours: float = 2.0,
) -> int:
    """Count consecutive posts published closer together than min_gap_hours."""
    timestamps = sorted(
        ts
        for p in posts
        if (ts := _parse_ts(p.get(timestamp_key))) is not None
    )
    bursts = 0
    for prev, curr in zip(timestamps, timestamps[1:]):
        hours = (curr - prev).total_seconds() / 3600.0
        if 0 <= hours < min_gap_hours:
            bursts += 1
    return bursts


def _check_view_spike_anomaly(
    ordered: list[tuple[datetime, dict[str, object]]],
    spike_ratio: float = 5.0,
) -> dict[str, Any]:
    """Compare the latest valid 14-day window against prior usual level."""
    valid: list[tuple[datetime, str, float]] = []
    for ts, p in ordered:
        v = _safe_float(p.get("views"))
        if v is not None and v >= 0.0:
            valid.append((ts, str(p.get("post_id") or "unknown_post"), v))

    if len(valid) < 3:
        return {"eligible": False, "raw_score": 0.0, "severity": 0.0, "ratio": 1.0, "post_id": None, "note": "", "spike_post_ids": []}

    if len(valid) < 10:
        best_r = 1.0
        best_pid: str | None = None
        best_note = ""
        sp_ids: list[str] = []
        vals = [item[2] for item in valid]
        for i in range(1, len(valid)):
            pm = _median(vals[:i])
            if pm > 0.0:
                r = vals[i] / pm
                if r >= spike_ratio:
                    sp_ids.append(valid[i][1])
                if r > best_r:
                    best_r = r
                    best_pid = valid[i][1]
                    best_note = f"Post views {vals[i]:,.0f} vs prior median {pm:,.0f} ({r:.1f}x)"
        sev = 0.0 if best_r < 3.0 else _clamp01((math.log(best_r) - math.log(3.0)) / (math.log(5.5) - math.log(3.0)) * 0.72)
        return {
            "eligible": False,
            "raw_score": 0.0,
            "severity": sev,
            "ratio": round(best_r, 3),
            "post_id": best_pid,
            "note": best_note,
            "spike_post_ids": sp_ids,
        }

    t_last = valid[-1][0].timestamp()
    cut14 = t_last - 14.0 * 86400.0
    rec = [item for item in valid if item[0].timestamp() >= cut14]
    pri = [item for item in valid if item[0].timestamp() < cut14]

    if len(rec) < 2:
        rec = valid[-3:]
        pri = valid[:-3]

    if len(pri) < 5:
        return {"eligible": False, "raw_score": 0.0, "severity": 0.0, "ratio": 1.0, "post_id": None, "note": "", "spike_post_ids": []}

    pri_arr = [float(x[2]) for x in pri[-60:]]
    rec_arr = [float(x[2]) for x in rec]
    pri_med = _median(pri_arr)
    rec_med = _median(rec_arr)
    if pri_med <= 0.0:
        return {"eligible": False, "raw_score": 0.0, "severity": 0.0, "ratio": 1.0, "post_id": None, "note": "", "spike_post_ids": []}

    ratio = rec_med / pri_med
    log_r = math.log1p(rec_med) - math.log1p(pri_med)
    pri_log_mean = sum(math.log1p(x) for x in pri_arr) / len(pri_arr)
    rec_log_mean = sum(math.log1p(x) for x in rec_arr) / len(rec_arr)
    lr_ml = rec_log_mean - pri_log_mean
    pri_p80 = _percentile(pri_arr, 80.0)
    frac_hi = sum(1 for x in rec_arr if x > pri_p80) / len(rec_arr)
    frac_25x = sum(1 for x in rec_arr if x > 2.5 * pri_med) / len(rec_arr)

    win_means: list[float] = []
    step_s = 14.0 * 86400.0
    cur_end = cut14
    t_vals = [x[0].timestamp() for x in valid]
    y_vals = [x[2] for x in valid]
    idx_hi = len(valid)
    for _ in range(26):
        w_lo = cur_end - step_s
        while idx_hi > 0 and t_vals[idx_hi - 1] >= cur_end:
            idx_hi -= 1
        idx_lo = idx_hi
        while idx_lo > 0 and t_vals[idx_lo - 1] >= w_lo:
            idx_lo -= 1
        if idx_hi - idx_lo >= 2:
            win_means.append(sum(math.log1p(y_vals[k]) for k in range(idx_lo, idx_hi)) / (idx_hi - idx_lo))
        cur_end = w_lo
        if idx_lo == 0:
            break

    if len(win_means) >= 4:
        w_mu = _median(win_means)
        w_mad = _median([abs(wm - w_mu) for wm in win_means])
        w_sd = max(1.4826 * w_mad, 0.25)
        z_m = (rec_log_mean - w_mu) / w_sd
    else:
        z_m = lr_ml / 0.45

    raw_score = 0.35 * lr_ml + 0.25 * log_r + 0.22 * max(-2.0, min(6.0, z_m)) + 0.40 * frac_hi + 0.35 * frac_25x
    peak_item = max(rec, key=lambda x: x[2])
    spike_post_ids = [peak_item[1]] if (ratio >= spike_ratio and rec_med >= 250.0) else []

    # Guard against low-ratio organic growth (e.g. 1.2x-2.1x on low-variance channels)
    # and tiny-view noise (e.g. 66 vs 3 views) triggering false view_spike flags.
    is_real_spike = (ratio >= 2.2) and (rec_med >= 250.0)
    note = (
        f"Recent 2-week median {rec_med:,.0f} vs usual {pri_med:,.0f} ({ratio:.1f}x, z={z_m:.1f})"
        if is_real_spike
        else ""
    )
    return {
        "eligible": True,
        "is_real_spike": is_real_spike,
        "raw_score": float(raw_score),
        "severity": 0.0,
        "ratio": round(ratio, 3),
        "rec_med": float(rec_med),
        "post_id": peak_item[1] if note else None,
        "note": note,
        "spike_post_ids": spike_post_ids,
    }


def _check_silence_gap_anomaly(
    ordered: list[tuple[datetime, dict[str, object]]],
    cutoff: datetime,
) -> dict[str, Any]:
    """Check longest historical gap and trailing inactivity relative to cadence."""
    if len(ordered) < 10:
        return {"eligible": False, "raw_score": 0.0, "post_id": None, "note": ""}

    gaps: list[tuple[float, str]] = []
    for (t_prev, _), (t_curr, p_curr) in zip(ordered, ordered[1:]):
        gap_days = (t_curr - t_prev).total_seconds() / 86400.0
        if gap_days >= 0.0:
            gaps.append((gap_days, str(p_curr.get("post_id") or "unknown_post")))

    if len(gaps) < 6:
        return {"eligible": False, "raw_score": 0.0, "post_id": None, "note": ""}

    gap_vals = [g for g, _ in gaps]
    idx_max = max(range(len(gap_vals)), key=lambda k: gap_vals[k])
    max_gap, max_post_id = gaps[idx_max]
    normal_gap = _median(gap_vals)
    other_gaps = sorted(gap_vals)[:-1]
    second_gap = other_gaps[-1] if other_gaps else normal_gap
    p90_other = max(_percentile(other_gaps, 90.0), 0.25)
    span_days = max((cutoff - ordered[0][0]).total_seconds() / 86400.0, 1.0)
    frac_span = max_gap / span_days

    lo_n = max(0, idx_max - 15)
    hi_n = min(len(gap_vals), idx_max + 16)
    nbr = gap_vals[lo_n:idx_max] + gap_vals[idx_max + 1 : hi_n]
    loc_p90 = max(_percentile(nbr, 90.0) if len(nbr) >= 5 else p90_other, 0.25)
    local_ratio = math.log1p(max_gap) - math.log1p(loc_p90)
    top2 = math.log1p((max_gap + 1.0) / (second_gap + 1.0))
    gap_sq_sum = sum(g * g for g in gap_vals)
    herf = (max_gap * max_gap) / max(gap_sq_sum, 1e-6)

    trail_days = max(0.0, (cutoff - ordered[-1][0]).total_seconds() / 86400.0)
    trail_bonus = 0.0
    if trail_days >= 45.0:
        trail_r = math.log1p(trail_days) - math.log1p(p90_other)
        if trail_r > 0.8:
            trail_bonus = min(1.5, 0.45 * (trail_r - 0.8))

    raw_score = 6.0 * frac_span + 0.55 * local_ratio + 0.65 * top2 + 2.8 * herf + trail_bonus

    # Guard: ignore steady uploaders whose longest gap is under 14 days and no trailing silence
    if max_gap < 14.0 and trail_bonus == 0.0:
        return {
            "eligible": True,
            "is_real_gap": False,
            "raw_score": 0.0,
            "post_id": None,
            "note": "",
        }

    if trail_bonus >= 0.6 and trail_days > max_gap:
        pid = str(ordered[-1][1].get("post_id") or "unknown_post")
        note = f"No uploads for {trail_days:.0f} days before cutoff (normal gap {normal_gap:.1f}d)"
    else:
        pid = max_post_id
        note = f"Longest silence gap {max_gap:.0f} days ({100.0 * frac_span:.0f}% of history span vs normal {normal_gap:.1f}d)"

    return {
        "eligible": True,
        "is_real_gap": True,
        "raw_score": float(raw_score),
        "post_id": pid,
        "note": note,
    }


def _topic_shift_from_embeddings(
    embs: Any,
    ts_list: list[datetime],
    pids_list: list[str],
) -> dict[str, Any]:
    """Semantic topic shift combining a sudden 5-post check and a 14-day window (clamped 5..15)."""
    import numpy as np

    if len(embs) < 12:
        return {"eligible": False, "raw_score": 0.0, "post_id": None, "note": ""}

    def score_for_k(k: int) -> tuple[float, float, float, float, float, Any, Any]:
        rec_e = embs[-k:]
        pri_e = embs[:-k]
        rec_c = rec_e.mean(axis=0)
        rec_c /= (np.linalg.norm(rec_c) + 1e-9)
        pri_c = pri_e.mean(axis=0)
        pri_c /= (np.linalg.norm(pri_c) + 1e-9)
        sim_rec = float(rec_c @ pri_c)
        sims_pri = pri_e @ pri_c
        mu_pri = float(np.mean(sims_pri))
        sd_pri = max(float(np.std(sims_pri)), 0.08)
        z_cent = (mu_pri - sim_rec) / sd_pri
        sim_rp = rec_e @ pri_e.T
        top3_rec = np.sort(sim_rp, axis=1)[:, -min(3, len(pri_e)) :].mean(axis=1)
        sim_pp = pri_e @ pri_e.T
        np.fill_diagonal(sim_pp, -1.0)
        top3_pri = np.sort(sim_pp, axis=1)[:, -min(3, max(1, len(pri_e) - 1)) :].mean(axis=1)
        z_knn = (float(np.mean(top3_pri)) - float(np.mean(top3_rec))) / max(float(np.std(top3_pri)), 0.06)
        raw = 0.35 * z_cent + 0.35 * z_knn + 4.0 * (0.75 - sim_rec)
        return raw, sim_rec, mu_pri, z_cent, z_knn, rec_e, pri_c

    cut14 = ts_list[-1] - timedelta(days=14)
    n_rec = sum(1 for t in ts_list if t >= cut14)
    kw = max(5, min(15, n_rec))
    if len(embs) - kw < 5:
        kw = 5

    best_k = 5
    best_tuple = score_for_k(5)
    if kw != 5:
        alt_tuple = score_for_k(kw)
        if alt_tuple[0] > best_tuple[0]:
            best_k = kw
            best_tuple = alt_tuple

    raw_score, sim_rec, mu_pri, z_cent, z_knn, rec_e, pri_c = best_tuple
    # Guard against formulaic/near-duplicate channels (e.g. sim 0.92 vs 0.93)
    # or creators whose recent titles are actually MORE similar to history than usual.
    is_real_shift = (sim_rec < 0.62) and (z_cent >= 0.30)
    indiv_sims = rec_e @ pri_c
    worst_idx = int(np.argmin(indiv_sims))
    post_id = pids_list[-best_k + worst_idx] if is_real_shift else None
    note = (
        f"Recent {best_k} titles shifted topic (semantic sim {sim_rec:.2f} vs norm {mu_pri:.2f}, z_cent={z_cent:.1f}, z_knn={z_knn:.1f})"
        if is_real_shift
        else ""
    )

    return {
        "eligible": True,
        "is_real_shift": is_real_shift,
        "raw_score": float(raw_score),
        "post_id": post_id,
        "note": note,
    }


def _check_topic_shift_tfidf(
    titled: list[tuple[datetime, str, str]],
) -> dict[str, Any]:
    """Fallback lexical TF-IDF topic shift check when MiniLM is unavailable."""
    if len(titled) < 12:
        return {"eligible": False, "raw_score": 0.0, "severity": 0.0, "post_id": None, "note": ""}

    cut14 = titled[-1][0] - timedelta(days=14)
    n_rec = sum(1 for t, _, _ in titled if t >= cut14)
    rec_k = max(5, min(15, n_rec))
    if len(titled) - rec_k < 5:
        rec_k = 5

    recent = titled[-rec_k:]
    earlier = titled[:-rec_k]
    recent_titles = [t for _, _, t in recent]
    earlier_titles = [t for _, _, t in earlier]

    sim_block = _tfidf_cosine_groups(recent_titles, earlier_titles, use_char_ngrams=True)
    chunk_sims: list[float] = []
    if len(earlier_titles) >= 15:
        step = max(5, (len(earlier_titles) - 5) // 4)
        for start in range(0, len(earlier_titles) - 5 + 1, step):
            chunk = earlier_titles[start : start + 5]
            rest = earlier_titles[:start] + earlier_titles[start + 5 :]
            if rest:
                chunk_sims.append(_tfidf_cosine_groups(chunk, rest, use_char_ngrams=True))
    baseline_sim = _median(chunk_sims) if chunk_sims else 0.25
    rel_sim = sim_block / max(baseline_sim, 0.12)

    if sim_block >= 0.20 or rel_sim >= 0.55:
        severity = 0.0
    else:
        severity = _clamp01((0.55 - rel_sim) / 0.45 * 0.80)
        if sim_block < 0.07:
            severity = max(severity, 0.62)

    post_id: str | None = None
    note = ""
    if severity > 0.0:
        worst_trip = min(
            recent,
            key=lambda item: _tfidf_cosine_groups([item[2]], earlier_titles, use_char_ngrams=True),
        )
        post_id = worst_trip[1]
        note = f"Recent {rec_k} titles shifted topic (TF-IDF sim {sim_block:.2f} vs baseline {baseline_sim:.2f})"

    return {
        "eligible": False,
        "raw_score": 0.0,
        "severity": severity,
        "post_id": post_id,
        "note": note,
    }


def _audit_creator_ordered(
    creator_id: str,
    cutoff: datetime,
    ordered: list[tuple[datetime, dict[str, object]]],
    pii_issues: list[str] | None = None,
    spike_ratio: float = 5.0,
    topic_res: dict[str, Any] | None = None,
    degraded_tfidf: bool = False,
) -> dict[str, object]:
    """Run all causal checks on one creator using fixed train_seen calibration."""
    flags: list[str] = list(pii_issues or [])
    if degraded_tfidf:
        flags.append("embedding_fallback_tfidf")
    evidence: list[dict[str, str]] = []
    existing_ev: set[str] = set()

    eligible_posts = [p for _, p in ordered]
    spike_res = _check_view_spike_anomaly(ordered, spike_ratio=spike_ratio)
    gap_res = _check_silence_gap_anomaly(ordered, cutoff=cutoff)

    if topic_res is None:
        titled = [
            (ts, str(p.get("post_id") or "unknown_post"), _clean_text(p.get("title")))
            for ts, p in ordered
        ]
        titled = [x for x in titled if x[2]][-45:]
        if len(titled) >= 12:
            embs = _encode_texts([x[2] for x in titled])
            if embs is not None:
                topic_res = _topic_shift_from_embeddings(
                    embs,
                    [x[0] for x in titled],
                    [x[1] for x in titled],
                )
            else:
                degraded_tfidf = True
                if "embedding_fallback_tfidf" not in flags:
                    flags.append("embedding_fallback_tfidf")
                topic_res = _check_topic_shift_tfidf(titled)
        else:
            topic_res = {"eligible": False, "raw_score": 0.0, "severity": 0.0, "post_id": None, "note": ""}

    # Batch-independent reference percentiles from frozen train_seen quantiles
    ref_ps: list[float] = []
    if spike_res["eligible"]:
        p_s = _ref_percentile("spike", float(spike_res["raw_score"]))
        if not spike_res.get("is_real_spike", True):
            # Cap non-spikes (ratio < 2.2x or rec_med < 250) strictly in clean band (>= 0.76 trust)
            p_s = min(p_s, 0.70)
        elif spike_res["ratio"] < 3.5 and p_s > 0.93:
            # Moderate 2.2x-3.5x jumps stay borderline, never auto-rejected
            p_s = 0.92
        ref_ps.append(p_s)
        if (p_s >= 0.90 or spike_res["spike_post_ids"]) and spike_res.get("is_real_spike", True):
            flags.append("view_spike")
            if spike_res["post_id"] and spike_res["note"] and str(spike_res["post_id"]) not in existing_ev:
                evidence.append({"type": "post", "id": str(spike_res["post_id"]), "note": str(spike_res["note"])})
                existing_ev.add(str(spike_res["post_id"]))
    elif spike_res["severity"] >= 0.25 or spike_res["spike_post_ids"]:
        flags.append("view_spike")
        ref_ps.append(min(0.99, 0.85 + 0.14 * float(spike_res["severity"])))
        if spike_res["post_id"] and spike_res["note"] and str(spike_res["post_id"]) not in existing_ev:
            evidence.append({"type": "post", "id": str(spike_res["post_id"]), "note": str(spike_res["note"])})
            existing_ev.add(str(spike_res["post_id"]))

    if gap_res["eligible"]:
        p_g = _ref_percentile("gap", float(gap_res["raw_score"])) if gap_res.get("is_real_gap", True) else 0.0
        ref_ps.append(p_g)
        if p_g >= 0.90 and gap_res.get("is_real_gap", True):
            flags.append("silence_gap")
            if gap_res["post_id"] and gap_res["note"] and str(gap_res["post_id"]) not in existing_ev:
                evidence.append({"type": "post", "id": str(gap_res["post_id"]), "note": str(gap_res["note"])})
                existing_ev.add(str(gap_res["post_id"]))

    if topic_res["eligible"]:
        p_t = _ref_percentile("topic", float(topic_res["raw_score"]))
        if not topic_res.get("is_real_shift", True):
            # Cap consistent/high-similarity channels strictly in clean band (>= 0.76 trust)
            p_t = min(p_t, 0.70)
        ref_ps.append(p_t)
        if p_t >= 0.90 and topic_res.get("is_real_shift", True):
            flags.append("topic_shift")
            if topic_res["post_id"] and topic_res["note"] and str(topic_res["post_id"]) not in existing_ev:
                evidence.append({"type": "post", "id": str(topic_res["post_id"]), "note": str(topic_res["note"])})
                existing_ev.add(str(topic_res["post_id"]))
    elif topic_res.get("severity", 0.0) >= 0.25:
        flags.append("topic_shift")
        ref_ps.append(min(0.99, 0.85 + 0.14 * float(topic_res["severity"])))
        if topic_res["post_id"] and topic_res["note"] and str(topic_res["post_id"]) not in existing_ev:
            evidence.append({"type": "post", "id": str(topic_res["post_id"]), "note": str(topic_res["note"])})
            existing_ev.add(str(topic_res["post_id"]))

    valid_view_count = sum(1 for _, p in ordered if (v := _safe_float(p.get("views"))) is not None and v >= 0.0)
    if len(eligible_posts) < 5:
        if "insufficient_history" not in flags:
            flags.append("insufficient_history")
        ref_ps.append(0.87)  # gentle borderline (~0.65 trust)
    elif valid_view_count == 0:
        if "no_matured_views" not in flags:
            flags.append("no_matured_views")
        ref_ps.append(0.87)  # gentle borderline (~0.65 trust)

    if pii_issues:
        ref_ps.append(min(0.99, 0.90 + 0.03 * len(pii_issues)))

    worst_ref_p = max(ref_ps) if ref_ps else 0.0
    trust = _ref_pct_to_trust(worst_ref_p)

    return {
        "creator_id": creator_id,
        "trust": trust,
        "flags": flags,
        "evidence": evidence,
        "eligible_posts": len(eligible_posts),
        "spike_post_ids": list(spike_res["spike_post_ids"]),
        "burst_count": detect_posting_bursts(eligible_posts),
    }


def audit_creator(
    creator: Mapping[str, object],
    posts: Iterable[Mapping[str, object]],
    as_of: str | datetime,
    spike_ratio: float = 5.0,
) -> dict[str, object]:
    """Audit one creator with strict ts < as_of and internal 7-day view masking."""
    pii_issues = validate_anonymized_creator(creator)
    cutoff, ordered = _filter_and_sort_posts(posts, as_of=as_of, mask_7d=True)
    if cutoff is None:
        return {
            "creator_id": str(creator.get("creator_id") or ""),
            "trust": 0.5,
            "flags": pii_issues + ["insufficient_history"],
            "evidence": [],
            "eligible_posts": 0,
            "spike_post_ids": [],
            "burst_count": 0,
        }
    return _audit_creator_ordered(
        str(creator.get("creator_id") or ""),
        cutoff=cutoff,
        ordered=ordered,
        pii_issues=pii_issues,
        spike_ratio=spike_ratio,
    )


def audit(
    posts: object,
    as_of: str | datetime,
    spike_ratio: float = 5.0,
) -> list[dict[str, object]]:
    """Bridge contract: audit(posts, as_of) -> one row per creator_id.

    Self-contained (strict ts < as_of, internal 7-day view masking) and
    batch-independent (calibrated against frozen clean train_seen quantiles).
    """
    rows = _coerce_records(posts)
    cutoff = _parse_ts(as_of)
    if not rows or cutoff is None:
        return []

    single_col = _is_single_collection_date(rows)
    by_creator: dict[str, list[tuple[datetime, dict[str, object]]]] = {}
    for row in rows:
        cid = str(row.get("creator_id") or "").strip()
        if not cid:
            continue
        ts = _parse_ts(row.get("published_at"))
        if ts is None or ts >= cutoff:
            continue
        by_creator.setdefault(cid, []).append(
            (ts, _mask_lagged_views(row, ts, cutoff, single_collection_date=single_col))
        )

    cids = sorted(by_creator)
    for cid in cids:
        by_creator[cid].sort(key=lambda item: item[0])

    # Batch-encode up to 45 latest titled posts per creator in one MiniLM pass
    batch_texts: list[str] = []
    batch_slices: dict[str, tuple[int, int, list[datetime], list[str]]] = {}
    titled_by_cid: dict[str, list[tuple[datetime, str, str]]] = {}
    for cid in cids:
        titled = [
            (ts, str(p.get("post_id") or "unknown_post"), _clean_text(p.get("title")))
            for ts, p in by_creator[cid]
        ]
        titled = [x for x in titled if x[2]][-45:]
        titled_by_cid[cid] = titled
        if len(titled) >= 12:
            start = len(batch_texts)
            batch_texts.extend(x[2] for x in titled)
            batch_slices[cid] = (start, len(batch_texts), [x[0] for x in titled], [x[1] for x in titled])

    all_embs = _encode_texts(batch_texts) if batch_texts else None
    degraded_tfidf = bool(batch_texts) and all_embs is None

    results: list[dict[str, object]] = []
    for cid in cids:
        if all_embs is not None and cid in batch_slices:
            s, e, ts_list, pid_list = batch_slices[cid]
            t_res = _topic_shift_from_embeddings(all_embs[s:e], ts_list, pid_list)
        elif len(titled_by_cid[cid]) >= 12:
            t_res = _check_topic_shift_tfidf(titled_by_cid[cid])
        else:
            t_res = {"eligible": False, "raw_score": 0.0, "severity": 0.0, "post_id": None, "note": ""}

        res = _audit_creator_ordered(
            cid,
            cutoff=cutoff,
            ordered=by_creator[cid],
            spike_ratio=spike_ratio,
            topic_res=t_res,
            degraded_tfidf=degraded_tfidf,
        )
        results.append({
            "creator_id": cid,
            "trust": float(res["trust"]),
            "flags": list(res["flags"]),
            "evidence": list(res["evidence"]),
        })
    return results


def _keyword_or_tfidf_fit_score(titles: Sequence[str], terms: Sequence[str]) -> tuple[float, list[str]]:
    """Lexical fallback score between creator titles and brief terms."""
    clean_terms = [t.strip() for t in terms if isinstance(t, str) and t.strip()]
    if not titles or not clean_terms:
        return 0.0, []

    term_tokens: list[tuple[str, set[str]]] = []
    for term in clean_terms:
        toks = set(_tokenize(term))
        if not toks:
            toks = {term.lower()}
        term_tokens.append((term, toks))

    joined_titles = [t.lower() for t in titles]
    matched_terms: list[str] = []
    phrase_hit_frac = 0.0
    for term, toks in term_tokens:
        low_term = term.lower()
        hits = sum(1 for tlow in joined_titles if (low_term in tlow or any(tok in tlow for tok in toks)))
        frac = hits / len(joined_titles)
        if frac > 0.0:
            matched_terms.append(term)
        phrase_hit_frac = max(phrase_hit_frac, frac)

    tfidf_sim = _tfidf_cosine_groups(titles, clean_terms, use_char_ngrams=True)
    return _clamp01(max(tfidf_sim, phrase_hit_frac * 0.85)), matched_terms


def fit(
    posts: object,
    brief: Mapping[str, object] | None,
    as_of: str | datetime,
    fit_threshold: float | None = None,
    avoid_threshold: float | None = None,
) -> list[dict[str, object]]:
    """Bridge contract: fit(posts, brief, as_of) -> one row per creator_id.

    Uses a time-anchored 28-day window (clamped 10..30 titled posts) strictly
    before as_of with a fixed similarity threshold (MiniLM embeddings with
    automatic TF-IDF fallback).
    """
    rows = _coerce_records(posts)
    cutoff = _parse_ts(as_of)
    if not rows or cutoff is None:
        return []

    brief_map = brief if isinstance(brief, Mapping) else {}
    topics = [str(t).strip() for t in (brief_map.get("topics") or []) if str(t).strip()]
    avoid = [str(a).strip() for a in (brief_map.get("avoid") or []) if str(a).strip()]

    by_creator: dict[str, list[tuple[datetime, str]]] = {}
    for row in rows:
        cid = str(row.get("creator_id") or "").strip()
        if not cid:
            continue
        ts = _parse_ts(row.get("published_at"))
        if ts is None or ts >= cutoff:
            continue
        text = _clean_text(row.get("title"))
        if text:
            by_creator.setdefault(cid, []).append((ts, text))
        else:
            by_creator.setdefault(cid, [])

    cut28 = cutoff - timedelta(days=28)
    cids = sorted(by_creator)
    titles_by_cid: dict[str, list[str]] = {}
    for cid in cids:
        items = by_creator[cid]
        items.sort(key=lambda x: x[0])
        recent = [t for ts, t in items if ts >= cut28]
        if len(recent) < 10:
            titles_by_cid[cid] = [t for _, t in items[-10:]]
        elif len(recent) > 30:
            titles_by_cid[cid] = recent[-30:]
        else:
            titles_by_cid[cid] = recent

    use_embs = False
    topic_embs = None
    avoid_embs = None
    title_embs = None
    title_slices: dict[str, tuple[int, int]] = {}

    if topics or avoid:
        all_titles: list[str] = []
        for cid in cids:
            ts_list = titles_by_cid[cid]
            if ts_list:
                s = len(all_titles)
                all_titles.extend(ts_list)
                title_slices[cid] = (s, len(all_titles))
        if all_titles:
            encode_list = list(topics) + list(avoid) + all_titles
            encoded = _encode_texts(encode_list)
            if encoded is not None:
                use_embs = True
                n_t = len(topics)
                n_a = len(avoid)
                topic_embs = encoded[:n_t] if n_t else None
                avoid_embs = encoded[n_t : n_t + n_a] if n_a else None
                title_embs = encoded[n_t + n_a :]

    f_thr = fit_threshold if fit_threshold is not None else (DEFAULT_FIT_THRESHOLD if use_embs else _TFIDF_FIT_THRESHOLD)
    a_thr = avoid_threshold if avoid_threshold is not None else (DEFAULT_AVOID_THRESHOLD if use_embs else _TFIDF_AVOID_THRESHOLD)

    results: list[dict[str, object]] = []
    for cid in cids:
        titles = titles_by_cid[cid]
        if not titles:
            results.append({"creator_id": cid, "fits": False, "reason": "No titled posts before as_of date"})
            continue
        if not topics and not avoid:
            results.append({"creator_id": cid, "fits": True, "reason": "No topic or avoid constraints specified in brief"})
            continue

        if use_embs and title_embs is not None and cid in title_slices:
            import numpy as np

            s, e = title_slices[cid]
            c_embs = title_embs[s:e]
            c_mean = c_embs.mean(axis=0)
            c_mean /= (np.linalg.norm(c_mean) + 1e-9)

            if avoid and avoid_embs is not None:
                sims_a = c_embs @ avoid_embs.T
                top_a_per_term = np.sort(sims_a, axis=0)[-min(3, len(c_embs)) :].mean(axis=0)
                best_a_idx = int(np.argmax(top_a_per_term))
                best_a_score = float(top_a_per_term[best_a_idx])
                if best_a_score >= a_thr:
                    results.append({
                        "creator_id": cid,
                        "fits": False,
                        "reason": f"Recent titles resemble avoided content ({avoid[best_a_idx]}; sim {best_a_score:.2f})",
                    })
                    continue

            if not topics or topic_embs is None:
                results.append({"creator_id": cid, "fits": True, "reason": "Clear of avoided content"})
                continue

            sims_t = c_embs @ topic_embs.T
            mean_t = c_mean @ topic_embs.T
            top3_t = np.sort(sims_t, axis=0)[-min(3, len(c_embs)) :].mean(axis=0)
            blend_t = 0.55 * mean_t + 0.45 * top3_t
            best_t_idx = int(np.argmax(blend_t))
            best_t_score = float(blend_t[best_t_idx])
            if best_t_score >= f_thr:
                matched = [topics[i] for i in range(len(topics)) if float(blend_t[i]) >= f_thr]
                results.append({
                    "creator_id": cid,
                    "fits": True,
                    "reason": f"Recent titles match {', '.join(matched[:3])} (sim {best_t_score:.2f})",
                })
            else:
                results.append({
                    "creator_id": cid,
                    "fits": False,
                    "reason": f"Low semantic similarity to brief topics ({', '.join(topics[:3])}; sim {best_t_score:.2f})",
                })
        else:
            avoid_score, avoid_hits = _keyword_or_tfidf_fit_score(titles, avoid)
            if avoid and avoid_score >= a_thr:
                results.append({
                    "creator_id": cid,
                    "fits": False,
                    "reason": f"Recent titles match avoided content ({', '.join(avoid_hits[:2])}; score {avoid_score:.2f})",
                })
                continue
            if not topics:
                results.append({"creator_id": cid, "fits": True, "reason": "Clear of avoided content"})
                continue
            topic_score, topic_hits = _keyword_or_tfidf_fit_score(titles, topics)
            if topic_score >= f_thr:
                hit_label = ", ".join(topic_hits[:3]) if topic_hits else ", ".join(topics[:2])
                results.append({
                    "creator_id": cid,
                    "fits": True,
                    "reason": f"Recent titles align with {hit_label} (score {topic_score:.2f})",
                })
            else:
                results.append({
                    "creator_id": cid,
                    "fits": False,
                    "reason": f"Low similarity to brief topics ({', '.join(topics[:3])}; score {topic_score:.2f})",
                })

    return results
