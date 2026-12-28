from __future__ import annotations

import numpy as np
import pandas as pd
from .checks import _filtered_posts, audit


def inject_planted_problems(posts: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict[str, str]]:
    """Alter 10 creators as the PS appendix describes. `posts` holds the sampled creators."""
    df = posts.copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df = df.sort_values(["creator_id", "published_at"]).reset_index(drop=True)
    df["views"] = df["views"].astype(float)
    chosen = rng.choice(sorted(df["creator_id"].unique()), size=10, replace=False)
    kinds = ["spike"] * 3 + ["gap"] * 3 + ["topic"] * 4
    altered = dict(zip(chosen, kinds))
    original = df.copy()

    for cid, kind in altered.items():
        own = df[df["creator_id"] == cid]
        dates = own["published_at"]
        if kind == "spike":
            two_weeks = pd.Timedelta(days=14)
            starts = [d for d in dates if ((dates >= d) & (dates < d + two_weeks)).sum() >= 2]
            if starts:
                start = starts[rng.integers(len(starts))]
                df.loc[own.index[(dates >= start) & (dates < start + two_weeks)], "views"] *= 5
        elif kind == "gap":
            span = (dates.max() - dates.min()) / 3
            start = dates.min() + span * 2 * rng.random()
            df = df.drop(index=own.index[(dates >= start) & (dates < start + span)])
        else:
            # "Unrelated topic": the donor whose title words overlap least.
            words = original.groupby("creator_id")["title"].agg(lambda t: set(" ".join(t).lower().split()))
            donors = words.drop(list(altered))
            donor = min(donors.index, key=lambda d: len(donors[d] & words[cid]) / max(len(donors[d] | words[cid]), 1))
            titles = original.loc[original["creator_id"] == donor, "title"].tail(5).to_numpy()
            last = own.index[-min(5, len(titles)):]
            df.loc[last, "title"] = titles[-len(last):]
    return df, altered


def jump_baseline(posts: pd.DataFrame, as_of: str) -> list[str]:
    """Creators ordered by largest jump: the lower of two posts in a row over the usual result."""
    jumps = {}
    for cid, grp in _filtered_posts(posts, as_of).groupby("creator_id"):
        views = grp["views"].dropna()
        usual = max(float(views.tail(10).median()), 1.0) if len(views) else 1.0
        pairs = np.minimum(views.to_numpy()[1:], views.to_numpy()[:-1])
        jumps[cid] = pairs.max() / usual if len(pairs) else 0.0
    return sorted(jumps, key=lambda c: (-jumps[c], c))


def run_benchmark(posts: pd.DataFrame, as_of: str, draws: int = 20, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    creators = sorted(posts["creator_id"].unique())
    if len(creators) < 20:
        raise ValueError("need at least 20 creators")
    totals = {"agent": 0, "baseline": 0, "spike": 0, "gap": 0, "topic": 0}
    for _ in range(draws):
        sample = rng.choice(creators, size=min(50, len(creators)), replace=False)
        altered_posts, altered = inject_planted_problems(posts[posts["creator_id"].isin(sample)], rng)
        scored = sorted(audit(altered_posts, as_of), key=lambda r: (r["trust"], r["creator_id"]))
        flagged = {r["creator_id"] for r in scored[:10]}
        for cid in flagged & altered.keys():
            totals["agent"] += 1
            totals[altered[cid]] += 1
        totals["baseline"] += len(set(jump_baseline(altered_posts, as_of)[:10]) & altered.keys())
    avg = {k: v / draws for k, v in totals.items()}
    return {
        "draws": float(draws),
        "avg_caught_out_of_10": avg["agent"],
        "baseline_caught_out_of_10": avg["baseline"],
        "spike_of_3": avg["spike"],
        "gap_of_3": avg["gap"],
        "topic_of_4": avg["topic"],
    }
