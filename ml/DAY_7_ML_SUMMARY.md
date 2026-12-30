# Day 7 ML Tuning Summary (Member 1 — `ml/`)

- **Team:** Mugiwara no Ichimi
- **Status:** Tuning complete, frozen models saved in `ml/artifacts/`, all contract wrappers verified. `final_test` and `buffer_30d` remain untouched.
- **Runtime LLM cost (ML pipeline):** **`$0.00`**

## 1. Topic Mapping (`ml/topics/`)
- **Method:** Offline pinned `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (rev `e8f8c211...`, `apache-2.0`) + cosine similarity against **124 frozen topics** (`topics.csv` + `topic_prototypes.npy`).
- **Contract:** `ml.topics.topic_mapper.topic_map(posts, as_of)` → `(post_id, topic_id)`.

## 2. Trend Scout (`ml/trend.py`, 4 PS pts)
- **Model:** 50/50 blend of `Ridge(alpha=100)` + `LightGBM Regressor` on **15 past-only features** (mean reversion vs. 12w/24w/52w, creator spread, 1w/2w turning points, YoY seasonality, day-of-year).
- **Results (5 official tuning dates `2026-08-07` → `2026-09-04`, hits/10):**
  - Random baseline: **`2.02 / 10`**
  - Momentum baseline: **`0.20 / 10`** (`[1, 0, 0, 0, 0]`)
  - **Trend Scout v1:** **`5.40 / 10`** (`[4, 8, 5, 5, 5]`)
- **1-year walk-forward check inside `train`:** **`5.52 / 10`** across 54 weekly dates (`min 3, max 9`), **`5.14 / 10`** across 14 independent 28-day blocks (vs. `2.02` Random, `1.76` Momentum).
- **Contract:** `ml.trend.forecast(posts, as_of)` → `(topic_id, label, growth)` (dynamic, zero precomputed cache on altered data).

## 3. Influencer Intel (`ml/influencer.py`, 22 PS pts)
- **Model:** CPU-only **2-seed bagged `LightGBM L1`** (`MAE` loss) + **`LightGBM Quantile (q10, q90)`** with **symmetric CQR** calibrated strictly on the last 10% chronological tail of `train_seen`.
- **Features:** **`70` history-only** (`predict_creators`) / **`119` post-level** (`predict_posts`: + shrinkage-smoothed duration-bucket ratios, format EWMA/quantiles, title hook cues). **Zero** `followers`, `price_per_post_inr`, or `creator_id`. Strict **7-day snapshot lag** (`published_at <= t - 7d`).
- **Results (tuning, 1,000-creator bootstrap 95% CIs):**

| Task | Split | Baseline MAE | Model MAE | Improvement (95% CI) | 80% Range Cov / Width *(base `w=3.0175`)* |
| --- | --- | ---: | ---: | :---: | :---: |
| `predict_creators` | `tuning_seen` | `0.9806` | **`0.9310`** | `+0.0496` `[+0.0398, +0.0603]` ✅ | **`79.09%`** / **`2.8620`** (`-5.2%`) |
| `predict_creators` | `tuning_unseen` | `1.1038` | **`1.0544`** | `+0.0495` `[+0.0221, +0.0674]` ✅ | **`83.63%`** / `3.4813` *(base `73.39%` ❌)* |
| `predict_posts` | `tuning_seen` | `0.9806` | **`0.8730`** | `+0.1076` `[+0.0887, +0.1298]` ✅ | **`79.03%`** / **`2.6845`** (**`-11.0%`**) |
| `predict_posts` | `tuning_unseen` | `1.1038` | **`1.0276`** | `+0.0763` `[+0.0509, +0.1126]` ✅ | **`82.33%`** / `3.3486` *(base `73.39%` ❌)* |

- **Honest `3-post-only` unseen check:** `1.1130` (`predict_creators`) / `1.1165` (`predict_posts`) vs. handicapped 10-post baseline `1.1038` (beats fair naive 3-post median `1.2226` by **`-0.110` MAE**).
- **Contracts:** `ml.influencer.predict_creators(posts, as_of)` and `ml.influencer.predict_posts(posts, as_of)`.

## 4. Remaining for Day 12–15
- Freeze commit ID on Day 12 → run `final_test` once (+ mandatory **200-post LLM baseline** on `100` seen + `100` unseen posts).
- Remember to state in the final report: *"Past posts suggest what may work; they do not prove what will."* (`PS p. 11`).
