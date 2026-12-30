# How Our Topic List Works (`ml/topics/`)

This folder turns YouTube video titles into **124 clean topics** (like *Sunscreen & SPF*, *BGMI Gameplay*, *Tesla & Cybertruck*, *Cooking & Easy Recipes*) for **Trend Scout**.

## Files (5 on GitHub + 1 local-only)
| File | What it does |
| :--- | :--- |
| `topics.csv` | The 124 frozen topics: IDs, names, genres, cutoffs (`0.45`–`0.55`), `proto_row_index`, and training counts. |
| `topic_prototypes.npy` | The 124 saved topic fingerprints (`124 x 384`, ~190 KB). |
| `topic_mapper.py` | The `topic_map(posts, as_of)` function the backend & Trend Scout call (`TOP_K = 3`, `MARGIN = 0.08`, deterministic emoji/FF-BGMI/NFL-Soccer guardrails, `NaN`-title safe). |
| `build_topics.py` | One script for all 4 steps (`--stage all\|seeds\|prototypes\|tune\|validate`). |
| `requirements.txt` | Pinned versions so teammates can reproduce results. |
| `topic_seeds.json` *(gitignored)* | Real example titles from `train_seen.csv` — generated locally by `build_topics.py --stage seeds` so raw YouTube titles are not pushed publicly. |

## How to Use It
```python
from ml.topics.topic_mapper import topic_map

# Always ignores videos published on or after as_of
# Always scores the title fresh (no stale cache by video ID)
pairs = topic_map(posts, as_of="2026-10-02")
```

To rebuild or re-tune (change `BASE_THRESHOLD = 0.55` inside `build_topics.py`):
```powershell
$py = "..\..\.venv\Scripts\python.exe"
$env:HF_HUB_OFFLINE = "1"   # omit on first run to download the model once
& $py build_topics.py --stage all
```

## Key Numbers (Real Outputs)
- **Built from `train_seen.csv` only** (`380,298` videos, `675` creators, `2024-01-01` → `2026-08-06`). Zero `final_test` or `buffer_30d` access.
- **Model:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` · pinned `sha`: `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` · license: `apache-2.0` · **zero paid LLM cost (`$0`)**.
- **Train coverage:** **`44.93%`** (`47.07%` non-English) · min `26` creators/topic · worst 1-creator share `46.6%`.
- **Tuning (`tuning_seen.csv`, `30,426` rows, `TOP_K = 3`, `MARGIN = 0.08` + guardrails):** **`42.91%`** coverage (`46.62%` non-ASCII, `60.83%` Hinglish) · **`85.49%`** top-1 genre match · **`1.67`** avg topics/matched row *(down from `3.31`)* · **`124 / 124`** active on all 5 dates · Random **`2.02 / 10`**, Momentum **`0.80 / 10`**, Trend Scout **`6.00 / 10`** `[8, 7, 6, 3, 6]`.
- **Unseen creators pre-test (`75` creators, `60,278` rows, `<= 2026-10-01`):** **`36.30%`** coverage (`32.10%` non-ASCII, `20.85%` Hinglish) · **`75.51%`** top-1 genre match *(up from `74.80%`)* · **`124 / 124`** active.
- **Deterministic guardrails verified (tuning / unseen):** Free Fire → BGMI **`0` / `0`** *(down from `11` / `943`)* · NFL → Soccer **`0` / `0`** *(down from `2` / `377`)* · `<3`-alnum/emoji false positives **`0` / `0`** *(down from `4` / `123`)*.
- **Speed (RTX 3050 6GB):** **`15.39s`** for `35,000` uncached rows (`1.55 GiB` VRAM).
- **SHA-256:** `topics.csv`: `f70ce0da9163afca4f9e9c1c393691c4cceddb17601880a41c405b40d31fdabb` · `topic_prototypes.npy`: `6caf395d49b4b525df619e6fb5e8ca9652c28b0026b33d3466e9fc4b0fcc98eb`.
