from __future__ import annotations

from datetime import datetime
from typing import Iterable, Mapping, Sequence


def _parse_ts(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not value:
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def filter_posts_as_of(
    posts: Iterable[Mapping[str, object]],
    as_of: str | datetime,
    timestamp_key: str = "published_at",
) -> list[dict[str, object]]:
    """Keep only posts strictly published at or before the as_of cutoff."""
    cutoff = _parse_ts(as_of)
    if cutoff is None:
        return []
    kept: list[dict[str, object]] = []
    for post in posts:
        ts = _parse_ts(post.get(timestamp_key))
        if ts is None:
            continue
        if ts.tzinfo is not None and cutoff.tzinfo is None:
            ts = ts.replace(tzinfo=None)
        elif ts.tzinfo is None and cutoff.tzinfo is not None:
            cutoff = cutoff.replace(tzinfo=None)
        if ts <= cutoff:
            kept.append(dict(post))
    return kept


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
            slice_vals = sorted(history[-window:])
            mid = len(slice_vals) // 2
            if len(slice_vals) % 2 == 1:
                out.append(slice_vals[mid])
            else:
                out.append(0.5 * (slice_vals[mid - 1] + slice_vals[mid]))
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
        key=lambda p: str(p.get(timestamp_key) or ""),
    )
    raw_views = [float(p.get(views_key) or 0.0) for p in ordered]
    baselines = rolling_median(raw_views, window=window)
    flagged: list[str] = []
    for post, current, base in zip(ordered, raw_views, baselines):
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
        if curr.tzinfo is not None and prev.tzinfo is None:
            prev = prev.replace(tzinfo=None)
        elif prev.tzinfo is not None and curr.tzinfo is None:
            curr = curr.replace(tzinfo=None)
        hours = (curr - prev).total_seconds() / 3600.0
        if 0 <= hours < min_gap_hours:
            bursts += 1
    return bursts


def audit_creator(
    creator: Mapping[str, object],
    posts: Iterable[Mapping[str, object]],
    as_of: str | datetime,
    spike_ratio: float = 5.0,
) -> dict[str, object]:
    """Compute trust score and audit flags without using post-cutoff data."""
    pii_issues = validate_anonymized_creator(creator)
    eligible_posts = filter_posts_as_of(posts, as_of=as_of)
    spike_posts = detect_view_spikes(eligible_posts, spike_ratio=spike_ratio)
    burst_count = detect_posting_bursts(eligible_posts)

    flags: list[str] = list(pii_issues)
    if spike_posts:
        flags.append("view_spike")
    if burst_count >= 3:
        flags.append("posting_burst")
    if not eligible_posts:
        flags.append("insufficient_history")

    score = 0.92
    score -= 0.35 * len(spike_posts)
    score -= 0.08 * burst_count
    score -= 0.25 * len(pii_issues)
    if not eligible_posts:
        score -= 0.30
    trust = round(max(0.05, min(0.99, score)), 2)

    return {
        "creator_id": str(creator.get("creator_id") or ""),
        "trust": trust,
        "flags": flags,
        "eligible_posts": len(eligible_posts),
        "spike_post_ids": spike_posts,
        "burst_count": burst_count,
    }
def fit(
    posts: Iterable[Mapping[str, object]],
    as_of: str | datetime,
    window: int = 14,
    spike_ratio: float = 5.0,
) -> dict[str, object]:
    """Fit causal baseline stats up to as_of without reading future posts."""
    eligible = filter_posts_as_of(posts, as_of=as_of)
    ordered = sorted(
        eligible,
        key=lambda p: str(p.get("published_at") or ""),
    )
    views_series = [float(p.get("views") or 0.0) for p in ordered]
    baselines = rolling_median(views_series, window=window)
    return {
        "as_of": as_of,
        "window": window,
        "spike_ratio": spike_ratio,
        "post_count": len(ordered),
        "median_views": baselines[-1] if baselines else 0.0,
    }


def audit(
    creator: Mapping[str, object],
    posts: Iterable[Mapping[str, object]],
    as_of: str | datetime,
    spike_ratio: float = 5.0,
) -> dict[str, object]:
    """Compatibility wrapper for package-level auditor.audit imports."""
    return audit_creator(creator, posts=posts, as_of=as_of, spike_ratio=spike_ratio)
