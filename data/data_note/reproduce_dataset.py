#!/usr/bin/env python3
"""
Reproducible YouTube Data API v3 fetch & cleaning script
EnCode 2027 — "Spend It Right" (Live2.ai Problem Statement)

Reproduces the exact schema, date window, livestream filtering, and engineered
features of the merged dataset (`videos.csv` with 20 columns, `channels.csv`
with 11 columns) using only public `channel_id` + team-assigned `Genre` from
`channels_seed.csv`.

Usage:
    pip install requests
    # Create a .env file (or export YOUTUBE_API_KEY / API_1 / API_2 / API_3):
    #   YOUTUBE_API_KEY=your_key_here
    python reproduce_dataset.py --seed channels_seed.csv --out-dir ./reproduced_data

Notes:
  - Uses official YouTube Data API v3 endpoints (`channels`, `playlistItems`,
    `videos`). No raw YouTube API data is bundled or redistributed.
  - Supports automatic failover across multiple keys (`YOUTUBE_API_KEY`,
    `API_1`, `API_2`, `API_3`, ...) on HTTP 403 quota errors.
  - Resumable via local checkpoint files inside `<out-dir>/_checkpoint/`.
  - Live snapshot counts (`view_count`, `like_count`, `comment_count`,
    `subscriber_count`) naturally drift when re-run on a later date, and
    deleted/private videos will not be returned by the API.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import random
import requests

API_BASE = "https://www.googleapis.com/youtube/v3"

# Fixed dataset window (UTC, inclusive)
DEFAULT_START_UTC = "2024-01-01T00:00:00Z"
DEFAULT_END_UTC = "2026-12-26T23:59:59Z"

# Exact output schemas matching merged_all_4
VIDEO_COLS = [
    "video_id",
    "channel_id",
    "channel_title",
    "published_at_utc",
    "title",
    "description",
    "tags",
    "live_broadcast_content",
    "duration",
    "view_count",
    "like_count",
    "comment_count",
    "duration_second",
    "publish_year",
    "publish_month",
    "publish_dayofweek",
    "title_len",
    "tag_count",
    "isShort",
    "Genre",
]

CHANNEL_COLS = [
    "channel_id",
    "channel_handle",
    "channel_title",
    "country",
    "channel_created_at",
    "uploads_playlist_id",
    "subscriber_count",
    "total_channel_views",
    "total_video_count",
    "videos_collected_count",
    "Genre",
]

# ISO-8601 duration parser (handles multi-day P#DT#H#M#S safely)
ISO_DUR_RE = re.compile(r"^P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?$")

# Secondary heuristic livestream filter removed by design:
# Filtering relies STRICTLY on official YouTube Data API v3 facts
# (`liveStreamingDetails`, `liveBroadcastContent`, `duration`, `viewCount`,
# and `publishedAt`) — zero title, tag, or description heuristics.
SHORTS_MAX_SECONDS = 180      # YouTube 3-minute Shorts threshold
MIN_POSTS_PER_CHANNEL = 40
MIN_SPAN_DAYS = 365

# Locked Day 3 split constants (Team Mugiwara no Ichimi, anchor = 2026-12-26)
LOCKED_RANDOM_SEED = 42
UNSEEN_FRACTION = 0.10
TRAIN_END_DATE = "2026-08-06"
TUNING_END_DATE = "2026-10-01"
FINAL_TEST_END_DATE = "2026-11-26"


def write_locked_splits(
    videos_csv: Path,
    channels_csv: Path,
    splits_dir: Path,
    seed: int = LOCKED_RANDOM_SEED,
    unseen_csv: Path | None = None,
) -> None:
    """Split videos.csv and channels.csv into the exact locked Day 3 files."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    with channels_csv.open("r", encoding="utf-8-sig", newline="") as f:
        ch_reader = csv.DictReader(f)
        c_cols = ch_reader.fieldnames or CHANNEL_COLS
        ch_rows = sorted(ch_reader, key=lambda r: r["channel_id"].strip())

    if unseen_csv and unseen_csv.exists():
        with unseen_csv.open("r", encoding="utf-8-sig", newline="") as f:
            unseen_cids = {r["channel_id"].strip() for r in csv.DictReader(f)}
    else:
        n_unseen = round(len(ch_rows) * UNSEEN_FRACTION)
        rng = random.Random(seed)
        unseen_cids = set(rng.sample([r["channel_id"].strip() for r in ch_rows], n_unseen))

    seen_c, unseen_c = 0, 0
    with (splits_dir / "channels_seen.csv").open("w", encoding="utf-8", newline="") as fs, \
         (splits_dir / "channels_unseen.csv").open("w", encoding="utf-8", newline="") as fu:
        ws = csv.DictWriter(fs, fieldnames=c_cols); ws.writeheader()
        wu = csv.DictWriter(fu, fieldnames=c_cols); wu.writeheader()
        for r in ch_rows:
            if r["channel_id"].strip() in unseen_cids:
                wu.writerow(r); unseen_c += 1
            else:
                ws.writerow(r); seen_c += 1

    split_files = [
        "train_seen.csv",
        "tuning_seen.csv",
        "final_test_seen.csv",
        "unseen_history_pre_test.csv",
        "final_test_unseen.csv",
        "buffer_30d_excluded.csv",
    ]
    counts: Counter[str] = Counter()
    with videos_csv.open("r", encoding="utf-8-sig", errors="replace", newline="") as fin:
        v_reader = csv.DictReader(fin)
        v_cols = v_reader.fieldnames or VIDEO_COLS
        fhs = {fn: (splits_dir / fn).open("w", encoding="utf-8", newline="") for fn in split_files}
        try:
            writers = {fn: csv.DictWriter(fh, fieldnames=v_cols) for fn, fh in fhs.items()}
            for w in writers.values():
                w.writeheader()
            for r in v_reader:
                d = r["published_at_utc"][:10]
                is_unseen = r["channel_id"].strip() in unseen_cids
                if d > FINAL_TEST_END_DATE:
                    target = "buffer_30d_excluded.csv"
                elif is_unseen:
                    target = "unseen_history_pre_test.csv" if d <= TUNING_END_DATE else "final_test_unseen.csv"
                else:
                    if d <= TRAIN_END_DATE:
                        target = "train_seen.csv"
                    elif d <= TUNING_END_DATE:
                        target = "tuning_seen.csv"
                    else:
                        target = "final_test_seen.csv"
                writers[target].writerow(r)
                counts[target] += 1
        finally:
            for fh in fhs.values():
                fh.close()

    print(f"\n=== SPLITS WRITTEN -> {splits_dir} (seed={seed}) ===")
    print(f"channels_seen.csv: {seen_c:,} | channels_unseen.csv: {unseen_c:,}")
    for fn in split_files:
        print(f"  {fn:30s}: {counts[fn]:,}")


def parse_iso_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.strip().replace("Z", "+00:00")).astimezone(timezone.utc)


def parse_duration_seconds(raw: str) -> int | None:
    if not raw:
        return None
    m = ISO_DUR_RE.match(raw.strip())
    if not m:
        return None
    d, h, mn, s = (int(x) if x else 0 for x in m.groups())
    return d * 86400 + h * 3600 + mn * 60 + s


def is_livestream_or_invalid(
    live_broadcast_content: str,
    live_streaming_details: dict[str, Any] | None,
    duration_sec: int | None,
) -> tuple[bool, str]:
    """Return (should_drop, reason) using YouTube Data API v3 facts ONLY."""
    if live_streaming_details:
        if "actualStartTime" in live_streaming_details or "scheduledStartTime" in live_streaming_details:
            return True, "api_live_streaming_details"
    lbc = (live_broadcast_content or "").strip().lower()
    if lbc and lbc != "none":
        return True, f"api_lbc_{lbc}"
    if duration_sec is None or duration_sec <= 0:
        return True, "zero_or_invalid_duration"
    return False, ""


def load_api_keys(env_path: Path) -> list[tuple[str, str]]:
    """Load API key(s) from environment variables and optional .env file."""
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if v and k not in os.environ:
                os.environ[k] = v

    keys: list[tuple[str, str]] = []
    preferred = ["YOUTUBE_API_KEY"] + [f"API_{i}" for i in range(1, 21)]
    seen_vals: set[str] = set()
    for name in preferred:
        val = os.getenv(name, "").strip()
        if val and val not in seen_vals:
            keys.append((name, val))
            seen_vals.add(val)

    if not keys:
        raise RuntimeError(
            "No YouTube API key found. Set YOUTUBE_API_KEY (or API_1, API_2, ...) "
            "in your environment or .env file."
        )
    return keys


class YouTubeClient:
    """Thread-safe YouTube Data API v3 client with automatic quota key rotation."""

    def __init__(self, api_keys: list[tuple[str, str]]) -> None:
        self._keys = api_keys
        self._idx = 0
        self._lock = threading.Lock()
        self._tls = threading.local()

    def _session(self) -> requests.Session:
        if not hasattr(self._tls, "session"):
            self._tls.session = requests.Session()
        return self._tls.session

    def _current_key(self) -> tuple[str | None, str | None]:
        with self._lock:
            if self._idx >= len(self._keys):
                return None, None
            return self._keys[self._idx]

    def _rotate(self, failed_name: str) -> bool:
        with self._lock:
            if self._idx < len(self._keys) and self._keys[self._idx][0] == failed_name:
                self._idx += 1
                if self._idx < len(self._keys):
                    print(
                        f"[KEY ROTATE] {failed_name} hit quota -> switching to {self._keys[self._idx][0]}",
                        flush=True,
                    )
                else:
                    print(f"[KEY EXHAUSTED] {failed_name} hit quota -> no keys left.", flush=True)
            return self._idx < len(self._keys)

    def get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        sess = self._session()
        for attempt in range(8):
            kname, kval = self._current_key()
            if not kval:
                raise RuntimeError("All configured YouTube API keys have exhausted their quota.")
            q = dict(params)
            q["key"] = kval
            try:
                resp = sess.get(f"{API_BASE}/{endpoint}", params=q, timeout=30)
            except requests.RequestException:
                time.sleep(min(2**attempt, 8))
                continue

            if resp.status_code == 200:
                return resp.json()

            body_low = resp.text.lower()
            if resp.status_code == 403 and any(
                tok in body_low for tok in ("quotaexceeded", "dailylimitexceeded", "userlimitexceeded")
            ):
                if not self._rotate(kname or ""):
                    raise RuntimeError("All configured YouTube API keys hit daily quota.")
                continue

            if resp.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(1.5 * (attempt + 1), 10))
                continue

            raise RuntimeError(f"YouTube API HTTP {resp.status_code} on {endpoint} ({kname}): {resp.text[:300]}")
        raise RuntimeError(f"Exceeded retry attempts on {endpoint}")


def chunked(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def load_seed(seed_csv: Path) -> list[tuple[str, str]]:
    """Read (channel_id, Genre) pairs from the public seed CSV."""
    rows: list[tuple[str, str]] = []
    seen: set[str] = set()
    with seed_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "channel_id" not in reader.fieldnames:
            raise ValueError(f"{seed_csv} must contain a 'channel_id' column.")
        genre_col = "Genre" if "Genre" in reader.fieldnames else ("genre" if "genre" in reader.fieldnames else None)
        for row in reader:
            cid = (row.get("channel_id") or "").strip()
            genre = (row.get(genre_col) or "").strip() if genre_col else ""
            if cid and cid not in seen:
                seen.add(cid)
                rows.append((cid, genre))
    return rows


def fetch_channels(client: YouTubeClient, seed_rows: list[tuple[str, str]]) -> dict[str, dict[str, str]]:
    genre_map = dict(seed_rows)
    cids = [cid for cid, _ in seed_rows]
    channels: dict[str, dict[str, str]] = {}
    for batch in chunked(cids, 50):
        data = client.get(
            "channels",
            {
                "part": "snippet,contentDetails,statistics",
                "id": ",".join(batch),
                "maxResults": 50,
            },
        )
        for item in data.get("items", []):
            cid = item["id"]
            snip = item.get("snippet", {})
            cd = item.get("contentDetails", {})
            stats = item.get("statistics", {})
            uploads = cd.get("relatedPlaylists", {}).get("uploads") or ("UU" + cid[2:] if cid.startswith("UC") else "")
            channels[cid] = {
                "channel_id": cid,
                "channel_handle": (snip.get("customUrl") or "").strip(),
                "channel_title": (snip.get("title") or "").strip(),
                "country": (snip.get("country") or "").strip(),
                "channel_created_at": (snip.get("publishedAt") or "").strip(),
                "uploads_playlist_id": uploads,
                "subscriber_count": str(stats.get("subscriberCount", "")),
                "total_channel_views": str(stats.get("viewCount", "")),
                "total_video_count": str(stats.get("videoCount", "")),
                "videos_collected_count": "0",
                "Genre": genre_map.get(cid, ""),
            }
    return channels


def fetch_playlist_video_ids(
    client: YouTubeClient,
    playlist_id: str,
    start_dt: datetime,
    end_dt: datetime,
) -> list[str]:
    """Fetch video IDs from an uploads playlist, stopping early once older than start_dt."""
    vids: list[str] = []
    page_token: str | None = None
    consecutive_old = 0
    while True:
        params: dict[str, Any] = {
            "part": "contentDetails",
            "playlistId": playlist_id,
            "maxResults": 50,
        }
        if page_token:
            params["pageToken"] = page_token
        data = client.get("playlistItems", params)
        items = data.get("items", [])
        if not items:
            break
        for item in items:
            cd = item.get("contentDetails", {})
            vid = (cd.get("videoId") or "").strip()
            pub_raw = (cd.get("videoPublishedAt") or "").strip()
            if not vid:
                continue
            if pub_raw:
                dt = parse_iso_utc(pub_raw)
                if dt < start_dt:
                    consecutive_old += 1
                    continue
                consecutive_old = 0
                if dt > end_dt:
                    continue
            vids.append(vid)
        # Uploads playlists are reverse-chronological; a full buffer of older items means done.
        if consecutive_old >= 100:
            break
        page_token = data.get("nextPageToken")
        if not page_token:
            break
    return vids


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce EnCode 2027 YouTube dataset (no livestreams, 2024-01-01 to 2026-12-26).")
    parser.add_argument("--seed", type=Path, default=Path("channels_seed.csv"), help="CSV with channel_id and Genre columns.")
    parser.add_argument("--env", type=Path, default=Path(".env"), help="Path to .env containing API key(s).")
    parser.add_argument("--out-dir", type=Path, default=Path("reproduced_data"), help="Output directory for videos.csv and channels.csv.")
    parser.add_argument("--start-utc", default=DEFAULT_START_UTC, help="Inclusive start UTC timestamp.")
    parser.add_argument("--end-utc", default=DEFAULT_END_UTC, help="Inclusive end UTC timestamp.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel threads for videos.list & playlist enumeration.")
    parser.add_argument("--keep-noncompliant-channels", action="store_true", help="Do not drop channels failing >=40 posts or >=365 days span.")
    parser.add_argument("--no-splits", action="store_true", help="Skip generating the locked train/tuning/test/unseen split CSVs.")
    parser.add_argument("--unseen-csv", type=Path, default=Path("unseen_creators.csv"), help="Optional locked unseen creators CSV (falls back to random seed).")
    parser.add_argument("--random-seed", type=int, default=LOCKED_RANDOM_SEED, help="Random seed for unseen creator split if --unseen-csv is absent.")
    args = parser.parse_args()

    start_dt = parse_iso_utc(args.start_utc)
    end_dt = parse_iso_utc(args.end_utc)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "_checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    pl_ckpt_path = ckpt_dir / "playlist_video_ids.json"
    vid_cache_path = ckpt_dir / "videos_raw.jsonl"

    api_keys = load_api_keys(args.env)
    print(f"Loaded {len(api_keys)} API key(s): {[k for k, _ in api_keys]}", flush=True)
    client = YouTubeClient(api_keys)

    # 1. Channels metadata
    seed_rows = load_seed(args.seed)
    print(f"[1/4] Fetching metadata for {len(seed_rows)} channels...", flush=True)
    channels = fetch_channels(client, seed_rows)
    print(f"      Retrieved {len(channels)} / {len(seed_rows)} channels.", flush=True)

    # 2. Enumerate video IDs within date window (resumable)
    if pl_ckpt_path.exists():
        pl_ckpt = json.loads(pl_ckpt_path.read_text(encoding="utf-8"))
        done_pls: set[str] = set(pl_ckpt.get("done", []))
        all_vids: list[str] = list(dict.fromkeys(pl_ckpt.get("video_ids", [])))
    else:
        done_pls = set()
        all_vids = []
    seen_vids = set(all_vids)

    todo_pls = [
        (cid, ch["uploads_playlist_id"])
        for cid, ch in channels.items()
        if ch["uploads_playlist_id"] and ch["uploads_playlist_id"] not in done_pls
    ]
    print(f"[2/4] Enumerating upload playlists ({len(todo_pls)} remaining, {len(done_pls)} cached)...", flush=True)
    pl_lock = threading.Lock()
    if todo_pls:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {
                ex.submit(fetch_playlist_video_ids, client, pl_id, start_dt, end_dt): (cid, pl_id)
                for cid, pl_id in todo_pls
            }
            completed = 0
            for fut in as_completed(futs):
                cid, pl_id = futs[fut]
                vids = fut.result()
                with pl_lock:
                    for v in vids:
                        if v not in seen_vids:
                            seen_vids.add(v)
                            all_vids.append(v)
                    done_pls.add(pl_id)
                    completed += 1
                    if completed % 25 == 0 or completed == len(todo_pls):
                        pl_ckpt_path.write_text(
                            json.dumps({"done": sorted(done_pls), "video_ids": all_vids}),
                            encoding="utf-8",
                        )
                        print(f"      Playlists: {completed}/{len(todo_pls)} | candidate video_ids={len(all_vids):,}", flush=True)

    # 3. Fetch full video details in 50-ID batches (resumable JSONL)
    cached_vids: set[str] = set()
    if vid_cache_path.exists():
        with vid_cache_path.open("r", encoding="utf-8") as cf:
            for line in cf:
                if line.strip():
                    cached_vids.add(json.loads(line)["id"])
    todo_vids = [v for v in all_vids if v not in cached_vids]
    batches = chunked(todo_vids, 50)
    print(f"[3/4] Fetching video details ({len(todo_vids):,} remaining in {len(batches):,} batches)...", flush=True)

    def fetch_video_batch(batch: list[str]) -> list[dict[str, Any]]:
        data = client.get(
            "videos",
            {
                "part": "snippet,contentDetails,statistics,liveStreamingDetails",
                "id": ",".join(batch),
                "maxResults": 50,
            },
        )
        return data.get("items", [])

    if batches:
        cache_lock = threading.Lock()
        done_b = 0
        t0 = time.time()
        with vid_cache_path.open("a", encoding="utf-8") as cf:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(fetch_video_batch, b) for b in batches]
                for fut in as_completed(futs):
                    items = fut.result()
                    with cache_lock:
                        for item in items:
                            cf.write(json.dumps(item, ensure_ascii=False) + "\n")
                        done_b += 1
                        if done_b % 250 == 0 or done_b == len(batches):
                            elapsed = time.time() - t0
                            rate = done_b / elapsed if elapsed > 0 else 0
                            eta = (len(batches) - done_b) / rate if rate > 0 else 0
                            print(f"      Batches: {done_b}/{len(batches)} | {elapsed:.1f}s elapsed | ETA {eta:.0f}s", flush=True)

    # 4. Filter, engineer exact features, verify, and write CSVs
    print("[4/4] Cleaning, filtering livestreams, and computing features...", flush=True)
    drop_reasons: Counter[str] = Counter()
    kept_rows: list[dict[str, str]] = []
    seen_out_vids: set[str] = set()
    ch_dates: dict[str, list[datetime]] = {}
    ch_counts: Counter[str] = Counter()

    with vid_cache_path.open("r", encoding="utf-8") as cf:
        for line in cf:
            if not line.strip():
                continue
            item = json.loads(line)
            vid = item.get("id", "").strip()
            if not vid or vid in seen_out_vids:
                continue
            snip = item.get("snippet", {})
            cd = item.get("contentDetails", {})
            stats = item.get("statistics", {})
            lsd = item.get("liveStreamingDetails")

            cid = (snip.get("channelId") or "").strip()
            if cid not in channels:
                drop_reasons["channel_not_in_seed"] += 1
                continue

            pub_raw = (snip.get("publishedAt") or "").strip()
            if not pub_raw:
                drop_reasons["missing_publish_date"] += 1
                continue
            dt = parse_iso_utc(pub_raw)
            if dt < start_dt or dt > end_dt:
                drop_reasons["outside_date_window"] += 1
                continue

            view_raw = stats.get("viewCount")
            if view_raw is None or str(view_raw).strip() == "":
                drop_reasons["missing_view_count"] += 1
                continue

            title = snip.get("title") or ""
            description = snip.get("description") or ""
            dur_raw = (cd.get("duration") or "").strip()
            dur_sec = parse_duration_seconds(dur_raw)
            lbc = (snip.get("liveBroadcastContent") or "none").strip()

            drop, reason = is_livestream_or_invalid(lbc, lsd, dur_sec)
            if drop:
                drop_reasons[reason] += 1
                continue

            tags_list = snip.get("tags") or []
            tags_str = "|".join(tags_list) if tags_list else ""
            tag_count = len([t for t in tags_list if t.strip()])
            is_short = "1" if (dur_sec is not None and 0 < dur_sec <= SHORTS_MAX_SECONDS) else "0"

            seen_out_vids.add(vid)
            ch_counts[cid] += 1
            if cid not in ch_dates:
                ch_dates[cid] = [dt, dt]
            else:
                if dt < ch_dates[cid][0]:
                    ch_dates[cid][0] = dt
                if dt > ch_dates[cid][1]:
                    ch_dates[cid][1] = dt

            kept_rows.append(
                {
                    "video_id": vid,
                    "channel_id": cid,
                    "channel_title": channels[cid]["channel_title"],
                    "published_at_utc": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "title": title,
                    "description": description,
                    "tags": tags_str,
                    "live_broadcast_content": lbc or "none",
                    "duration": dur_raw,
                    "view_count": str(view_raw),
                    "like_count": str(stats["likeCount"]) if "likeCount" in stats else "",
                    "comment_count": str(stats["commentCount"]) if "commentCount" in stats else "",
                    "duration_second": f"{float(dur_sec):.1f}",
                    "publish_year": str(dt.year),
                    "publish_month": str(dt.month),
                    "publish_dayofweek": str(dt.weekday()),
                    "title_len": str(len(title)),
                    "tag_count": str(tag_count),
                    "isShort": is_short,
                    "Genre": channels[cid]["Genre"],
                }
            )

    # Enforce PS minimums (>=40 posts and >=365 days span)
    if args.keep_noncompliant_channels:
        valid_cids = set(channels.keys())
    else:
        valid_cids = {
            cid
            for cid in channels
            if ch_counts[cid] >= MIN_POSTS_PER_CHANNEL
            and cid in ch_dates
            and (ch_dates[cid][1] - ch_dates[cid][0]).days >= MIN_SPAN_DAYS
        }
        dropped_ch = len(channels) - len(valid_cids)
        if dropped_ch:
            print(f"      Dropped {dropped_ch} channel(s) failing >=40 posts or >=12m span.", flush=True)
        kept_rows = [r for r in kept_rows if r["channel_id"] in valid_cids]

    # Sort deterministically
    kept_rows.sort(key=lambda r: (r["channel_id"], r["published_at_utc"], r["video_id"]))

    videos_out = args.out_dir / "videos.csv"
    with videos_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=VIDEO_COLS)
        writer.writeheader()
        writer.writerows(kept_rows)

    final_counts = Counter(r["channel_id"] for r in kept_rows)
    channels_out = args.out_dir / "channels.csv"
    final_channels = []
    for cid in sorted(valid_cids):
        row = dict(channels[cid])
        row["videos_collected_count"] = str(final_counts[cid])
        final_channels.append(row)

    with channels_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CHANNEL_COLS)
        writer.writeheader()
        writer.writerows(final_channels)

    print("\n=== REPRODUCED DATASET SUMMARY ===")
    print(f"videos.csv:   {len(kept_rows):,} rows | {len(VIDEO_COLS)} cols -> {videos_out}")
    print(f"channels.csv: {len(final_channels):,} rows | {len(CHANNEL_COLS)} cols -> {channels_out}")
    print(f"Date window:  {args.start_utc} -> {args.end_utc}")
    print(f"Drop reasons: {dict(drop_reasons.most_common())}")

    if not args.no_splits:
        write_locked_splits(
            videos_out,
            channels_out,
            args.out_dir / "splits",
            seed=args.random_seed,
            unseen_csv=args.unseen_csv if args.unseen_csv.exists() else None,
        )


if __name__ == "__main__":
    main()
