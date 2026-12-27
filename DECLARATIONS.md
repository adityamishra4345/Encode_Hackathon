# Declarations (PS Rule, p. 11)

A simple running list of every dataset, model, library, and AI tool we use.

- **Team:** Mugiwara no Ichimi
- **Updated:** `2026-12-27`

## Data
- **YouTube Data API v3** (`channels.list`, `playlistItems.list`, `videos.list`) — follows YouTube API Services Developer Policies & Terms of Service. Collected on `2026-12-26` (`750` channels, `530,876` videos). We share the fetch script and seed IDs instead of raw payloads. Details in [DAY_3_DATA_NOTE.md](./data/data_note/DAY_3_DATA_NOTE.md).

## Models
- **`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** (Hugging Face, revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, license `apache-2.0`) — free local model used in [ml/topics/README.md](./ml/topics/README.md) to match video titles to topics by meaning. Runs on our GPU with `$0` API cost.
- **Influencer Intel, Trend Scout, Campaign Auditor, Runtime LLM:** not built yet (will add here as we build them).

## Libraries (`ml/` & `ml/topics/`)
- Pinned in [ml/topics/requirements.txt](./ml/topics/requirements.txt): `torch==2.11.0+cu128`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `huggingface-hub==2.8.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `scipy==1.18.1`. Also installed for `ml/`: `pyarrow==27.0.0`, `lightgbm==4.7.0`.
- Data scripts also use Python standard library + `requests`.

## AI Tools Used
- **Antigravity (Gemini Helium)** — helped audit the dataset, write scripts, draft the initial topic descriptions in `ml/topics/build_topics.py` (from `train_seen.csv` only), and write docs. No paid LLM API is called by our topic code (`$0`).

## Honesty Notes
- Creator data is used only for this challenge (no outreach, no private profiling).
- Follower count is only for the rate card and most-followed baseline — never a model input.
- `final_test` and the 30-day buffer are not touched during training or tuning.
- Past posts suggest what may work; they do not prove what will.
