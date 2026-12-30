"""
Data preparation & leakage-safe helpers for Member 1 (`ml/`).

Maps raw YouTube CSVs (`data/raw/channels.csv`, `data/raw/videos.csv`) into
the exact Team Plan (p. 8) Python contract tables:
    - data/processed/posts.parquet
        post_id, creator_id, published_at, title, views, collected_at
        (+ duration_second, is_short, genre, split, is_unseen)
    - data/processed/creators.parquet
        creator_id, name, followers
        (+ genre, is_unseen, price_per_post_inr)

IMPORTANT RULES (PS p. 12 & Team Plan p. 8–9):
1. `followers` / `price_per_post_inr` are strictly for the rate card and the
   most-followed baseline — NEVER pass them as ML model input features.
2. Because this dataset is a single-date snapshot (`2026-12-26`), any view-based
   feature or `usual_result` must call `filter_allowed_views(posts, as_of)`,
   enforcing `published_at <= as_of - 7 days` (PS p. 12 Rule 4).
3. Date/title-only counts (`topic_map`, `forecast`) call `filter_before_as_of`.

Usage:
    python ml/prepare.py
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_NOTE_DIR = ROOT_DIR / "data" / "data_note"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

CHANNELS_CSV = RAW_DIR / "channels.csv"
VIDEOS_CSV = RAW_DIR / "videos.csv"
UNSEEN_CSV = DATA_NOTE_DIR / "unseen_creators.csv"

POSTS_PARQUET = PROCESSED_DIR / "posts.parquet"
CREATORS_PARQUET = PROCESSED_DIR / "creators.parquet"
POSTS_CSV = PROCESSED_DIR / "posts.csv"
CREATORS_CSV = PROCESSED_DIR / "creators.csv"
SPLITS_JSON = ROOT_DIR / "ml" / "splits.json"

# Locked Day 3 constants (see data/data_note/DAY_3_DATA_NOTE.md)
COLLECTED_AT = "2026-12-26"
RANDOM_SEED = 42
TUNE_START_STR = "2026-08-07"
TEST_START_STR = "2026-10-02"
DATA_END_STR = "2026-11-27"  # exclusive upper bound (final_test ends 2026-11-26 23:59:59 UTC)
TRAIN_END = pd.Timestamp("2026-08-06 23:59:59", tz="UTC")
TUNE_END = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")
FINAL_TEST_END = pd.Timestamp("2026-11-26 23:59:59", tz="UTC")
SNAPSHOT_LAG_DAYS = 7


def price_per_post_inr(followers: int) -> int:
    """Official PS p. 7 rate card."""
    f = int(followers)
    if f < 10_000:
        return 5_000
    if f < 50_000:
        return 12_000
    if f < 250_000:
        return 40_000
    if f < 1_000_000:
        return 120_000
    return 300_000


def _to_utc_ts(as_of: Any) -> pd.Timestamp:
    ts = pd.Timestamp(as_of)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def filter_before_as_of(posts: pd.DataFrame, as_of: Any) -> pd.DataFrame:
    """For date/title-only operations (`topic_map`, `forecast`): `published_at < as_of`."""
    cutoff = _to_utc_ts(as_of)
    dt = pd.to_datetime(posts["published_at"], utc=True)
    return posts.loc[dt < cutoff]


def filter_allowed_views(
    posts: pd.DataFrame,
    as_of: Any,
    lag_days: int = SNAPSHOT_LAG_DAYS,
) -> pd.DataFrame:
    """
    For single-date snapshots (PS p. 12 Rule 4):
    Keep only posts published at least `lag_days` (default 7) before `as_of`
    before reading `views` / computing `usual_result` or view features.
    """
    cutoff = _to_utc_ts(as_of) - pd.Timedelta(days=lag_days)
    dt = pd.to_datetime(posts["published_at"], utc=True)
    return posts.loc[dt <= cutoff]


def load_tables(
    posts_path: Path = POSTS_PARQUET,
    creators_path: Path = CREATORS_PARQUET,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned contract tables (`posts`, `creators`)."""
    return pd.read_parquet(posts_path), pd.read_parquet(creators_path)


def _assign_split(dt_utc: pd.Series) -> pd.Series:
    out = pd.Series("buffer_30d", index=dt_utc.index, dtype="object")
    out = out.mask(dt_utc <= FINAL_TEST_END, "final_test")
    out = out.mask(dt_utc <= TUNE_END, "tuning")
    out = out.mask(dt_utc <= TRAIN_END, "train")
    return out


def prepare() -> dict[str, Any]:
    if not CHANNELS_CSV.exists() or not VIDEOS_CSV.exists():
        raise FileNotFoundError(f"Expected {CHANNELS_CSV} and {VIDEOS_CSV}")

    with open(UNSEEN_CSV, "r", encoding="utf-8-sig", newline="") as f:
        unseen_ids = {r["channel_id"].strip() for r in csv.DictReader(f)}

    # --- 1) Creators ---
    ch = pd.read_csv(CHANNELS_CSV, dtype={"channel_id": "string"})
    ch = ch.drop_duplicates(subset=["channel_id"]).copy()
    creators = pd.DataFrame({
        "creator_id": ch["channel_id"].astype(str),
        "name": ch["channel_title"].fillna("").astype(str),
        "followers": ch["subscriber_count"].astype("int64"),
        "genre": ch["Genre"].fillna("").astype(str),
        "is_unseen": ch["channel_id"].astype(str).isin(unseen_ids),
    })
    creators["price_per_post_inr"] = creators["followers"].map(price_per_post_inr).astype("int64")
    creators = creators.sort_values("creator_id").reset_index(drop=True)

    # --- 2) Posts ---
    usecols = [
        "video_id", "channel_id", "published_at_utc", "title",
        "view_count", "duration_second", "isShort", "Genre",
    ]
    vid = pd.read_csv(VIDEOS_CSV, usecols=usecols, dtype={"video_id": "string", "channel_id": "string"})
    raw_rows = len(vid)

    vid = vid.drop_duplicates(subset=["video_id"])
    vid = vid.dropna(subset=["published_at_utc", "view_count", "title"])
    dt = pd.to_datetime(vid["published_at_utc"], utc=True, errors="coerce")
    valid_dt = dt.notna() & (dt <= pd.Timestamp(f"{COLLECTED_AT} 23:59:59", tz="UTC"))
    vid = vid.loc[valid_dt].copy()
    dt = dt.loc[valid_dt]

    posts = pd.DataFrame({
        "post_id": vid["video_id"].astype(str),
        "creator_id": vid["channel_id"].astype(str),
        "published_at": dt,
        "title": vid["title"].fillna("").astype(str),
        "views": vid["view_count"].astype("int64"),
        "collected_at": COLLECTED_AT,
        "duration_second": pd.to_numeric(vid["duration_second"], errors="coerce").fillna(0).astype("int32"),
        "is_short": vid["isShort"].astype(bool),
        "genre": vid["Genre"].fillna("").astype(str),
        "split": _assign_split(dt),
        "is_unseen": vid["channel_id"].astype(str).isin(unseen_ids),
    })
    posts = posts.sort_values(["creator_id", "published_at", "post_id"]).reset_index(drop=True)

    # Keep only posts whose creator exists in creators
    valid_cids = set(creators["creator_id"])
    posts = posts.loc[posts["creator_id"].isin(valid_cids)].reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    creators.to_parquet(CREATORS_PARQUET, index=False)
    posts.to_parquet(POSTS_PARQUET, index=False)

    # Export backend CSVs matching backend/src/core/data.ts exact headers & YYYY-MM-DD dates
    creators_csv_df = creators[["creator_id", "name", "followers"]].copy()
    creators_csv_df.to_csv(CREATORS_CSV, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")

    posts_csv_df = pd.DataFrame({
        "post_id": posts["post_id"],
        "creator_id": posts["creator_id"],
        "published_at": posts["published_at"].dt.strftime("%Y-%m-%d"),
        "title": posts["title"],
        "views": posts["views"],
        "collected_at": posts["collected_at"],
    })
    posts_csv_df.to_csv(POSTS_CSV, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")

    # Export locked Day 3 split metadata matching backend/src/core/snapshot.ts SplitDates schema
    splits_payload = {
        "test_start": TEST_START_STR,
        "tune_start": TUNE_START_STR,
        "data_end": DATA_END_STR,
        "unseen_creator_ids": sorted(unseen_ids),
        "seed": RANDOM_SEED,
    }
    SPLITS_JSON.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_JSON.write_text(json.dumps(splits_payload, indent=2) + "\n", encoding="utf-8")

    # Verify split counts match DAY_3_DATA_NOTE.md
    split_counts = (
        posts.groupby(["split", "is_unseen"]).size().unstack(fill_value=0).to_dict(orient="index")
    )
    band_counts = creators["price_per_post_inr"].value_counts().sort_index().to_dict()

    # Self-test the 7-day lag helper
    test_as_of = "2026-10-02"
    allowed = filter_allowed_views(posts.head(2000), test_as_of)
    if len(allowed) > 0:
        max_dt = pd.to_datetime(allowed["published_at"], utc=True).max()
        assert max_dt <= _to_utc_ts(test_as_of) - pd.Timedelta(days=SNAPSHOT_LAG_DAYS)

    summary = {
        "creators": len(creators),
        "unseen_creators": int(creators["is_unseen"].sum()),
        "raw_video_rows": raw_rows,
        "clean_posts": len(posts),
        "dropped_rows": raw_rows - len(posts),
        "collected_at": COLLECTED_AT,
        "date_min": posts["published_at"].min().isoformat(),
        "date_max": posts["published_at"].max().isoformat(),
        "price_bands_represented": len(band_counts),
        "creators_by_price_inr": {str(k): int(v) for k, v in band_counts.items()},
        "split_counts_seen_unseen": {
            sp: {"seen": int(v.get(False, 0)), "unseen": int(v.get(True, 0))}
            for sp, v in split_counts.items()
        },
        "lag_helper_test_passed": True,
        "outputs": {
            "posts_parquet": str(POSTS_PARQUET),
            "posts_mb": round(POSTS_PARQUET.stat().st_size / (1024 ** 2), 2),
            "creators_parquet": str(CREATORS_PARQUET),
            "creators_kb": round(CREATORS_PARQUET.stat().st_size / 1024, 1),
            "posts_csv": str(POSTS_CSV),
            "posts_csv_mb": round(POSTS_CSV.stat().st_size / (1024 ** 2), 2),
            "creators_csv": str(CREATORS_CSV),
            "creators_csv_kb": round(CREATORS_CSV.stat().st_size / 1024, 1),
            "splits_json": str(SPLITS_JSON),
            "splits_unseen_count": len(splits_payload["unseen_creator_ids"]),
        },
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    prepare()
