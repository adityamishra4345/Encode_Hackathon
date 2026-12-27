# Data Note & Reproduction Package — Team Mugiwara no Ichimi

**EnCode 2027 · "Spend It Right" (Live2.ai Problem Statement)**

## Files in This Folder
| File | Description |
| :--- | :--- |
| `DAY_3_DATA_NOTE.md` | Locked Day 3 Data Note (sources, licences, dataset size, known gaps, split dates, seed `42`, and all 75 held-out unseen creators). |
| `reproduce_dataset.py` | One-command YouTube Data API v3 fetch, pure API-fact cleaning, feature engineering, and split script. |
| `channels_seed_final.csv` | Public seed list of **`750` `channel_id`s + team-assigned `Genre`** (no scraped API metrics redistributed). |
| `unseen_creators.csv` | Locked **10% (`75`) held-out unseen creators** sampled with `random.Random(42)`. |
| `README.md` | Reproduction instructions (this file). |

---

## One-Command Reproduction

### 1. Install Dependency
```bash
pip install requests
```

### 2. Configure YouTube Data API v3 Key(s)
Create a `.env` file in this folder (never commit `.env`!):
```env
API_1=your_youtube_api_key_1
API_2=your_youtube_api_key_2
API_3=your_youtube_api_key_3
```
*(A full fresh run uses ~**22,000–23,000 quota units**, i.e., ~3 standard 10,000-unit daily keys. The script rotates keys automatically on HTTP 403 quota errors and saves resumable checkpoints in `<out-dir>/_checkpoint/`.)*

### 3. Run
```bash
python reproduce_dataset.py \
  --seed channels_seed_final.csv \
  --unseen-csv unseen_creators.csv \
  --out-dir ./reproduced_data \
  --workers 12
```

### Outputs Produced
- `reproduced_data/videos.csv` (**20 cols**, `2024-01-01T00:00:00Z` → `2026-12-26T23:59:59Z`, pure API-fact filtering only — zero title/tag/description heuristics)
- `reproduced_data/channels.csv` (**11 cols**, all channels passing `>=40` posts and `>=365` days span)
- `reproduced_data/splits/` (exact locked Day 3 splits):
  - `channels_seen.csv` (`675`) & `channels_unseen.csv` (`75`)
  - `train_seen.csv` (`2024-01-01` → `2026-08-06`)
  - `tuning_seen.csv` (`2026-08-07` → `2026-10-01`)
  - `final_test_seen.csv` (`2026-10-02` → `2026-11-26`)
  - `unseen_history_pre_test.csv` (`2024-01-01` → `2026-10-01`)
  - `final_test_unseen.csv` (`2026-10-02` → `2026-11-26`)
  - `buffer_30d_excluded.csv` (`2026-11-27` → `2026-12-26`)

---

## Reproducibility & Policy Notes
- **Why raw CSVs aren't bundled:** Per YouTube API Services Developer Policies (and PS p. 10), we share only this fetch script, public `channel_id` + `Genre` seed list, and saved predictions instead of redistributing raw API response payloads.
- **Expected live API drift:** Re-running on a future date returns slightly updated `view_count`, `like_count`, `comment_count`, and `subscriber_count` snapshots and omits videos deleted or made private after `2026-12-26`.
- **No heuristic filtering:** All exclusions rely strictly on YouTube Data API v3 facts (`liveStreamingDetails`, `liveBroadcastContent != 'none'`, `duration <= 0s` / invalid, missing `viewCount`, and date bounds).
