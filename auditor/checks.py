from __future__ import annotations

import re
from typing import Any
import numpy as np
import pandas as pd


VIEW_LAG_DAYS = 7


def _utc(values):
    return pd.to_datetime(values, errors="coerce", utc=True)


def _filtered_posts(posts: pd.DataFrame, as_of: str) -> pd.DataFrame:
    df = posts.copy()
    df["published_at"] = _utc(df["published_at"])
    cutoff = _utc(as_of)
    df = df[df["published_at"] <= cutoff].copy()
    # Views from a single-date snapshot are only usable after the lag (PS rule 4).
    mature = df["published_at"] <= cutoff - pd.Timedelta(days=VIEW_LAG_DAYS)
    df["views"] = pd.to_numeric(df["views"], errors="coerce").where(mature)
    return df.sort_values(["creator_id", "published_at"], kind="stable")


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) > 2}


def audit(posts: pd.DataFrame, as_of: str) -> list[dict[str, Any]]:
    df = _filtered_posts(posts, as_of)
    rows: list[dict[str, Any]] = []

    for creator_id, grp in df.groupby("creator_id", sort=False):
        seen = grp.dropna(subset=["views"]).set_index("published_at")["views"]
        dates = grp["published_at"].dt.tz_localize(None).to_numpy()

        spike_score = 0.0
        if len(seen) >= 2:
            window = seen.rolling("14D", min_periods=2).median()
            spike = window.max() / max(float(seen.median()), 1.0)
            spike_score = 0.0 if np.isnan(spike) else float(spike)

        gap_score = 0.0
        if len(dates) >= 3:
            gaps_days = np.diff(dates).astype("timedelta64[D]").astype(float)
            med_gap = max(float(np.median(gaps_days)), 1.0)
            gap_score = float(np.max(gaps_days) / med_gap)

        titles = grp["title"].fillna("").astype(str).tolist()
        shift_score = 0.0
        if len(titles) >= 8:
            early = set().union(*(_tokenize(t) for t in titles[:-5]))
            recent = set().union(*(_tokenize(t) for t in titles[-5:]))
            if early and recent:
                shift_score = float(1.0 - (len(early & recent) / max(len(recent), 1)))

        rows.append(
            {
                "creator_id": creator_id,
                "spike_score": spike_score,
                "gap_score": gap_score,
                "shift_score": shift_score,
            }
        )

    if not rows:
        return []

    out_df = pd.DataFrame(rows)
    n = len(out_df)
    for col in ("spike_score", "gap_score", "shift_score"):
        out_df[f"{col}_rank"] = out_df[col].rank(method="min", ascending=True).sub(1) / max(n, 1)

    results: list[dict[str, Any]] = []
    for _, r in out_df.sort_values("creator_id").iterrows():
        worst_risk = max(r["spike_score_rank"], r["gap_score_rank"], r["shift_score_rank"])
        trust = round(float(np.clip(1.0 - worst_risk, 0.0, 1.0)), 4)
        flags: list[str] = []
        evidence: list[dict[str, str]] = []
        if r["spike_score"] >= 3.5:
            flags.append("view_spike")
            evidence.append({"metric": "rolling_14d_median_ratio", "value": f"{r['spike_score']:.2f}"})
        if r["gap_score"] >= 4.0:
            flags.append("long_gap")
            evidence.append({"metric": "max_gap_ratio", "value": f"{r['gap_score']:.2f}"})
        if r["shift_score"] >= 0.85:
            flags.append("topic_shift")
            evidence.append({"metric": "recent_title_drift", "value": f"{r['shift_score']:.2f}"})
        results.append(
            {
                "creator_id": r["creator_id"],
                "trust": trust,
                "flags": flags,
                "evidence": evidence,
            }
        )
    return results


def fit(posts: pd.DataFrame, brief: dict[str, Any], as_of: str, threshold: float = 0.05) -> list[dict[str, Any]]:
    df = _filtered_posts(posts, as_of)
    topics = {t.lower() for t in (brief.get("topics") or [])}
    avoid = {a.lower() for a in (brief.get("avoid") or [])}

    results: list[dict[str, Any]] = []
    for creator_id, grp in df.groupby("creator_id", sort=False):
        recent_titles = " ".join(grp["title"].fillna("").astype(str).tail(15).tolist()).lower()
        tokens = _tokenize(recent_titles)
        hits = sum(1 for t in topics if t in recent_titles or any(w in tokens for w in _tokenize(t)))
        blocked = any(a in recent_titles for a in avoid)
        score = hits / max(len(topics), 1)
        fits = (not blocked) and (score >= threshold)
        reason = "Matches avoid list" if blocked else f"Matched {hits}/{max(len(topics), 1)} brief topics"
        results.append({"creator_id": creator_id, "fits": fits, "reason": reason})
    return results
