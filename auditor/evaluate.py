from __future__ import annotations

import numpy as np
import pandas as pd
from .checks import audit


def inject_planted_problems(posts: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, set[str]]:
    df = posts.copy()
    df["published_at"] = pd.to_datetime(df["published_at"])
    creators = sorted(df["creator_id"].unique().tolist())
    chosen = list(rng.choice(creators, size=min(10, len(creators)), replace=False))
    altered = set(chosen)

    for cid in chosen[:3]:
        mask = df["creator_id"] == cid
        dates = df.loc[mask, "published_at"]
        if len(dates):
            anchor = dates.min() + pd.Timedelta(days=int(rng.integers(0, 30)))
            in_win = mask & (df["published_at"] >= anchor) & (df["published_at"] < anchor + pd.Timedelta(days=14))
            df.loc[in_win, "views"] = df.loc[in_win, "views"] * 5.0

    for cid in chosen[3:6]:
        idx = df.index[df["creator_id"] == cid].tolist()
        if len(idx) >= 6:
            drop_len = max(1, len(idx) // 3)
            start = int(rng.integers(0, len(idx) - drop_len))
            df = df.drop(index=idx[start : start + drop_len])

    for cid in chosen[6:10]:
        idx = df.index[df["creator_id"] == cid].tolist()
        if len(idx) >= 5:
            df.loc[idx[-5:], "title"] = "unrelated crypto airdrop giveaway"

    return df, altered


def run_benchmark(posts: pd.DataFrame, as_of: str, draws: int = 20, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    caught_counts: list[int] = []
    for _ in range(draws):
        sample_creators = rng.choice(
            sorted(posts["creator_id"].unique()),
            size=min(50, posts["creator_id"].nunique()),
            replace=False,
        )
        sub = posts[posts["creator_id"].isin(sample_creators)].copy()
        altered_posts, altered_ids = inject_planted_problems(sub, rng)
        scored = sorted(audit(altered_posts, as_of), key=lambda r: r["trust"])
        flagged_10 = {r["creator_id"] for r in scored[:10]}
        caught_counts.append(len(flagged_10 & altered_ids))
    return {"draws": float(draws), "avg_caught_out_of_10": float(np.mean(caught_counts))}
