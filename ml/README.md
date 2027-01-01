# `ml/` — Member 1 Guide (Data, Topics, Trend Scout & Influencer Intel)

Everything needed to run, integrate, and verify Member 1's ML pipeline (`26 / 50` objective PS points, **`$0.00` runtime LLM cost**).

## 1. Files in `ml/`

| File | What it does |
| --- | --- |
| `prepare.py` | Cleans raw CSVs into `data/processed/posts.parquet` & `creators.parquet`; provides `filter_allowed_views()` (7-day lag) & `price_per_post_inr()`. |
| `topics/` | Frozen 124-topic offline MiniLM matcher with `TOP_K = 3` (`MARGIN = 0.08`) + deterministic guardrails (`topic_map(posts, as_of)`). See [topics/README.md](./topics/README.md). |
| `build_trend_data.py` | Tags `train_seen + tuning_seen` (`< 2026-10-02`) once into `data/processed/topic_counts_pretest.parquet` (plus `topic_events_pretest.parquet` for per-event Trend Scout v2 training). |
| `trend.py` | **Trend Scout v2** (`ExtraTreesRegressor + LogisticRegression(is_winner)` z-blend + `Ridge` calibration anchor, 22 past-only features = 15 base + 7 anti-spam/adoption; zero `views` dependency) + live `forecast(posts, as_of)` contract. |
| `influencer.py` | **Influencer Intel v2.1** (100% CPU-only 4-model blend: `L1×2 + Huber + ExtraTrees`, `81f` / `174f` + 2-model CQR range) + live `predict_creators` / `predict_posts` contracts. |
| `artifacts/` | Frozen trained models (`trend_model.joblib` `7.78 MB`, `influencer_models.joblib` `28.54 MB`). Zero raw YouTube data. |
| `verify_contracts.py` | 5-suite automated audit checking schemas, future cutoffs, 7-day lag, altered data, zero `followers` use, and determinism. |
| `requirements.txt` | Pinned CPU package versions for `ml/` (install `topics/requirements.txt` as well for `topic_map` / `forecast` GPU support). |
| `DAY_7_ML_SUMMARY.md` | Short tuning summary ready for the Day 7 one-pager. |

## 2. Setup & Quick Commands

```powershell
# 1. Activate venv and install pinned dependencies
.\.venv\Scripts\Activate.ps1
pip install -r ml/requirements.txt

# 2. Rebuild master parquet tables (only if raw CSVs were freshly downloaded)
python ml/prepare.py

# 3. Rebuild Trend Scout tuning table (only if topic mapper changes)
python ml/build_trend_data.py

# 4. Retrain & save frozen models (tuning check only — never reads final_test)
python ml/trend.py
python ml/influencer.py

# 5. Run the 5-suite contract & anti-leakage audit
$env:HF_HUB_OFFLINE = "1"
python ml/verify_contracts.py
```

## 3. Backend Contract Cheat-Sheet (for Member 2)

Every function drops `published_at >= as_of`, computes dynamically on whatever `posts` table is passed in (never caches by `post_id`), and never uses `followers` or `price_per_post_inr`:

| Function | Exact Return Columns | Notes |
| --- | --- | --- |
| `ml.topics.topic_mapper.topic_map(posts, as_of)` | `post_id`, `topic_id` | Offline MiniLM (`rev e8f8c211...`), `TOP_K = 3`, `MARGIN = 0.08`, emoji/FF-BGMI/NFL-Soccer guardrails. |
| `ml.trend.forecast(posts, as_of)` | `topic_id`, `label`, `growth` | Calls `topic_map` live; active topics (`>= 10` posts in prior 8w), sorted desc. |
| `ml.influencer.predict_creators(posts, as_of)` | `creator_id`, `usual_result`, `log_low`, `log_mid`, `log_high`, `history_posts` | History-only (`81` feats), strict `<= as_of - 7d` view lag, no future title/duration. |
| `ml.influencer.predict_posts(posts, as_of)` | `post_id`, `creator_id`, `published_at`, `usual_result`, `log_low`, `log_mid`, `log_high`, `history_posts` | Post-level (`174` feats incl. duration kNN, IDF token kNN, multilingual char-4-gram & joint `dur×char4` kNN), strict `<= t_i - 7d` view lag. |

*(Convert predictions back to views with `(usual_result + 1) * exp(log_value) - 1`. Note: `predict_posts` excludes rows with `published_at >= as_of`, so pass `as_of = target_day + 1` if you want to score a post stamped on `target_day`.)*

## 4. Verified Tuning Scores (Pre-Freeze Reference)

- **Trend Scout v2 (`4 pts`, 5 tuning dates `2026-08-07` → `09-04`):** **`6.20 / 10`** (`[9, 5, 7, 4, 6]`; Ridge anchor `6.20`, ExtraTrees `6.00`, LogReg `6.60`) vs. Random `2.02` & Momentum `0.80` *(1-year walk-forward CV inside `train`: **`CV54 = 6.093 / 10`**, **`IND4 = 6.096 / 10`** across all 4 monthly phases [`p0 = 6.14`], **`50 / 50 (100.0%)`** rolling 5-week windows beating both baselines, **`CV50 = 6.132`**, `min 4.40`, `max 7.40`; 5-seed paired gain vs. `f79199c` `v1`: **`+0.330` `CV54`**, 95% CI `[+0.067, +0.596]`, winning **`39 / 50 (78%)`** rolling 5-week windows)*.
- **Influencer Intel v2.1 (`22 pts`, 100% CPU-only 4-model blend `L1×2 + Huber + ExtraTrees`, 10,000-creator bootstrap 95% CIs):**
  - `predict_creators` (`81` feats, `need_text=False`, `14.4s` for all 673 seen creators): seen **`0.9309`** (base `0.9806`, CI `[+0.0392, +0.0602]`), unseen **`1.0410`** *(down from `1.0544`)* (base `1.1038`, CI `[+0.0293, +0.0774]`), 80% range seen **`79.07%`** (`w=2.8589`, `-5.3%`), unseen **`83.06%`** (`w=3.4691`, base failed `73.39%`).
  - `predict_posts` (`174` feats, `+char4 + joint dur×char4 kNN`): seen **`0.8539`** *(down from `0.8730` `v1` / `0.8558` `164f`; paired `v2.1 vs 164f` **`+0.0019 [+0.0007, +0.0031]`**)* (base `0.9806`, CI `[+0.1054, +0.1479]`), unseen **`1.0101`** *(down from `1.0276` `v1` / `1.0173` `164f`; paired `v2.1 vs 164f` **`+0.0072 [+0.0008, +0.0101]`**)* (base `1.1038`, CI `[+0.0638, +0.1304]`), 80% range seen **`78.57%`** (`w=2.6075`, `-13.6%`), unseen **`80.68%`** (`w=3.2035`).
  - Honest `3-post-only` unseen check: **`1.1052`** (`creators`, down from `1.1130`) / `1.1266` (`posts` `164f`) vs. handicapped 10-post baseline `1.1038` *(beats fair naive 3-post median `1.2226` by `-0.117` / `-0.096` MAE)*.

---

## 5. How to Run Final Testing Yourself (AFTER Day 12 Freeze)

Write one small script (e.g. `ml/run_final_test.py`) **only after** you submit your Day 12 commit ID. **Never retrain or change any parameter after Step 0!**

### Step 0 — Freeze first
1. Push your final code + `ml/artifacts/` + `DECLARATIONS.md` to GitHub.
2. Record the exact commit ID (`git rev-parse HEAD`) and send it to your team leader **before** opening `final_test`.

### Step 1 — Trend Scout Final Test (`2026-10-02` → `2026-10-30`)
1. Tag seen posts with `split` in `["train", "tuning", "final_test"]` (seen creators only — **still exclude `buffer_30d`!**) via `topic_map(pre, as_of="2026-11-27")` and save per-event pairs (`post_id, creator_id, topic_id, date, split`) to `data/processed/topic_events_prebuffer.parquet`.
2. Load grids and event index with `posts, creators, ev_index = load_events_and_grids(prebuffer_events_path)`.
3. Load your **frozen** `ml/artifacts/trend_model.joblib` via `bundle = load_artifact()` — **do NOT call `fit_models()` again.**
4. Loop over the 5 final-test weekly dates:
   `["2026-10-02", "2026-10-09", "2026-10-16", "2026-10-23", "2026-10-30"]`
   - Call `make_snapshot(posts, creators, d, with_target=True, ev_index=ev_index)`. *(Check: `2026-10-30 + 27d = 2026-11-26`, exact last day of `final_test`!)*
   - Score **Random** (`10 * winners / active`), **Momentum** (`score_top10(snap, "momentum")`), and your **frozen model** (`predict_calibrated_log_growth(bundle, snap)`).
   - Print per-date hits and the 5-date average.

### Step 2 — Influencer Intel Final Test (`final_test_seen`, `final_test_unseen`, `3-post-only`)
1. Load `posts.parquet` filtering `split` in `["train", "tuning", "final_test"]` (**never `buffer_30d`!**).
2. Run `build_features(df)` once (and `build_features(df[df["is_unseen"]], max_hist_override=3)` for the `3-post-only` report).
3. Slice ONLY `split == "final_test"`:
   - `ft_seen` (`~is_unseen`), `ft_unseen` (`is_unseen`), `ft_unseen_3post` (`is_unseen`, override=3).
4. Load your **frozen** `ml/artifacts/influencer_models.joblib` via `load_artifacts()` — **do NOT refit!**
5. Compute the constant baseline range `[p10, p90]` strictly from `train_seen["y"]` (`[-1.3965, +1.6210]`, width `3.0175`).
6. Score both `"creators"` and `"posts"` bundles using `_predict_bundle(bundle, split_df)` and `bootstrap_ci_mae(y, mid, creator_ids)` (1,000-creator bootstrap, 95% CI).
7. Record `80% range` coverage `%` and average width `mean(hi - lo)` on both `ft_seen` and `ft_unseen`.

### Step 3 — Mandatory 200-Post LLM Baseline (`PS p. 13, 16`)
1. Using a fixed random seed (e.g. `42`), sample **`100` rows from `ft_seen`** and **`100` rows from `ft_unseen`** (must have `>= 10` allowed earlier posts `<= t - 7d`).
2. For each post, give your chosen LLM **ONLY**:
   - The post `title` (caption)
   - The `published_at` date
   - The **exact 10 earlier allowed view counts** (`<= t - 7d`) — **NO creator name, NO followers, NO duration!**
   - Ask it to output a single predicted view count (or `log_y`).
3. Save and commit to the repo (no need to commit raw titles if avoiding YouTube text — store `post_id`, `split`, `model_name`, `prompt_template`, `predicted_y`, `actual_y`, `api_cost_usd` — and record the model name & cost in `DECLARATIONS.md`).
4. Run a **1,000-creator bootstrap 95% CI** comparing **your frozen model vs. the LLM** on **those exact 200 posts** (`|llm_err| - |model_err|`).

### Step 4 — Save & Double-Check Before Submission
- Save final summary JSON/CSV predictions (not raw YouTube payloads) inside `report/` or `ml/results/`.
- Check one final rule from `PS p. 11`: include the exact line *"Past posts suggest what may work; they do not prove what will"* in your 6-page PDF report.
- Never alter `ml/trend.py`, `ml/influencer.py`, or `ml/artifacts/` after seeing `final_test` scores.
