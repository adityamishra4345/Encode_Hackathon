from __future__ import annotations

import re
from typing import Any
import numpy as np
import pandas as pd


def _filtered_posts(posts: pd.DataFrame, as_of: str) -> pd.DataFrame:
    df = posts.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    cutoff = pd.to_datetime(as_of)
    df = df[df["published_at"].notna() & (df["published_at"] <= cutoff)].copy()
    df["views"] = pd.to_numeric(df["views"], errors="coerce").fillna(0.0)
    return df.sort_values(["creator_id", "published_at"])


def _tokenize(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) > 2}


def audit(posts: pd.DataFrame, as_of: str) -> list[dict[str, Any]]:
    df = _filtered_posts(posts, as_of)
    rows: list[dict[str, Any]] = []

    for creator_id, grp in df.groupby("creator_id", sort=False):
        views = grp["views"].to_numpy(dtype=float)
        dates = grp["published_at"].to_numpy()
        usual = float(np.median(views[-10:])) if len(views) >= 1 else 0.0
        denom = max(usual, 1.0)

        spike_score = 0.0
        if len(grp) >= 2:
            s = grp.set_index("published_at")["views"].sort_index()
            rolling_med = s.rolling("14D", min_periods=1).median().to_numpy(dtype=float)
            spike_score = float(np.max(rolling_med) / denom)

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
        out_df[f"{col}_rank"] = out_df[col].rank(method="average", ascending=True) / max(n, 1)

    results: list[dict[str, Any]] = []
    for _, r in out_df.iterrows():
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
