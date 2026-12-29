# Declarations (PS Rule, p. 11)

A simple running list of every dataset, model, library, and AI tool used in this project.

- **Team:** Mugiwara no Ichimi
- **Updated:** `2026-12-29`

## Data
- **YouTube Data API v3** (`channels.list`, `playlistItems.list`, `videos.list`) — follows YouTube API Services Developer Policies & Terms of Service. Collected on `2026-12-26` (`750` channels, `530,876` videos). The repo shares the fetch script and seed IDs instead of raw payloads. Details in [DAY_3_DATA_NOTE.md](./data/data_note/DAY_3_DATA_NOTE.md).

## Models (`ml/`)
- **Topic Mapper (`ml/topics/`):** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Hugging Face, revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`, license `apache-2.0`) — free local model matching video titles to 124 frozen topics by cosine similarity (`$0` API cost).
- **Trend Scout (`ml/trend.py`):** 50/50 blend of `scikit-learn` `Ridge(alpha=100)` + `LightGBM` Regressor (`n_estimators=150`) trained on 15 past-only features (`train_seen <= 2026-07-10`). Frozen artifact: `ml/artifacts/trend_model.joblib` (`$0` API cost).
- **Influencer Intel (`ml/influencer.py`):** 2-seed bagged `LightGBM L1` (`regression_l1`, `MAE` loss) + `LightGBM Quantile (q10, q90)` with symmetric Conformalized Quantile Regression (`CQR`) calibrated on the last 10% chronological tail of `train_seen`. Two separate models: `predict_creators` (`70` history-only features) and `predict_posts` (`119` features: + duration buckets, format, title cues). Frozen artifact: `ml/artifacts/influencer_models.joblib` (`$0` API cost).
- **Influencer Intel 200-post LLM baseline, Campaign Auditor, Runtime LLM:** pending (will be declared here with model name, prompt, and exact cost once run).

## Libraries (`ml/` & `ml/topics/`)
- Pinned in [ml/requirements.txt](./ml/requirements.txt): `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.10.0`, `lightgbm==4.7.0`, `pyarrow==27.0.0`, `joblib==1.6.0`.
- Pinned in [ml/topics/requirements.txt](./ml/topics/requirements.txt): `torch==2.11.0+cu128`, `sentence-transformers==6.3.0`, `transformers==5.27.1`, `huggingface-hub==2.8.0`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `numpy==2.5.5`, `pandas==3.1.2`, `scikit-learn==1.10.0`, `scipy==1.18.1`.
- Data scripts also use Python standard library + `requests`.

## AI Tools Used
- **Antigravity (Gemini Helium)** — assisted with dataset auditing, script authoring, drafting initial topic descriptions in `ml/topics/build_topics.py` (from `train_seen.csv` only), experiment tracking, and documentation. Zero paid LLM API is called by any `ml/` code (`$0` runtime cost).

## Honesty Notes
- Creator data is used only for this challenge (no outreach, no private profiling).
- Follower count and price band are strictly for the rate card and most-followed baseline — never model inputs.
- `final_test` and `buffer_30d` are not touched during training, tuning, or CQR calibration.
- Single-date snapshot lag rule (`published_at <= t - 7 days`) is strictly enforced for all view-based features and `usual_result`.
- Past posts suggest what may work; they do not prove what will.
