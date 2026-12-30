"""Build daily topic counts from train_seen + tuning_seen only (for fast tuning)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.prepare import load_tables
from ml.topics.topic_mapper import topic_map

OUT = ROOT / "data" / "processed" / "topic_counts_pretest.parquet"

def main():
    posts, _ = load_tables()
    # Strictly seen creators in train + tuning ONLY (never final_test, buffer, or unseen)
    pre = posts[(posts["split"].isin(["train", "tuning"])) & (~posts["is_unseen"])].copy()
    pre["date"] = pd.to_datetime(pre["published_at"], utc=True).dt.strftime("%Y-%m-%d")

    pairs = topic_map(pre, as_of="2026-10-02")
    merged = pairs.merge(pre[["post_id", "creator_id", "date", "split"]], on="post_id", how="left")

    daily = (
        merged.groupby(["topic_id", "date", "split"], as_index=False)
        .agg(posts=("post_id", "count"), creators=("creator_id", "nunique"))
        .sort_values(["topic_id", "date"])
        .reset_index(drop=True)
    )
    daily.to_parquet(OUT, index=False)
    print(f"Saved {OUT.name}: {len(daily):,} rows | {daily['topic_id'].nunique()} topics | "
          f"{daily['date'].min()} -> {daily['date'].max()}")
    print(daily["split"].value_counts().to_dict())

if __name__ == "__main__":
    main()
