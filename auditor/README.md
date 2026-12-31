# `auditor/` — Campaign Auditor

Causal creator anomaly detection (`audit`) and brief-fit classification (`fit`).

## Contracts

| Function | Return Schema (one row per `creator_id`) | Notes |
| --- | --- | --- |
| `auditor.audit(posts, as_of)` | `creator_id`, `trust` (`0.05..0.99`), `flags`, `evidence` | Accepts `DataFrame` or `list[dict]`. Enforces `published_at < as_of` and internal 7-day view lag masking (in single-snapshot exports with one distinct `collected_at`, masks only `published_at > as_of - 7 days`; in multi-snapshot tables, also masks `collected_at >= as_of`). Emits `no_matured_views` when a creator has `>= 5` posts but `0` matured views. Batch-independent. |
| `auditor.fit(posts, brief, as_of)` | `creator_id`, `fits` (`bool`), `reason` | Time-anchored 28-day window (clamped `10..30` titled posts) strictly before `as_of`. Fixed MiniLM cosine thresholds: `0.42` topics / `0.48` avoid (`0.10` / `0.28` TF-IDF fallback). |
| `auditor.checks.audit_creator(creator, posts, as_of)` | Single-creator dict | Helper for `evaluate.py` and `smoke_test.py`. |

`evidence` items use the format `{"type": "post", "id": "<post_id>", "note": "<reason>"}`.

## Signals & Calibration

1. **View spike (`view_spike`)**: latest valid 14-day window vs prior 60 posts (`lr_mean_log`, `lr_med`, robust `z` vs past 14-day windows, `frac > p80`, `frac > 2.5x median`).
2. **Silence gap (`silence_gap`)**: `max_gap / history_span`, local neighborhood `p90` gap ratio, `max_gap / 2nd_largest_gap`, Herfindahl gap dominance, and trailing inactivity (`>= 45` days silent before `as_of`).
3. **Topic shift (`topic_shift`)**: batched multilingual MiniLM embeddings (reuses the bridge encoder when loaded) taking the stronger of a sudden 5-post shift and a time-anchored 14-day shift (clamped `5..15` posts) via centroid + kNN cosine drop.

When MiniLM is unavailable, `audit()` falls back to character+word TF-IDF and attaches the `embedding_fallback_tfidf` flag. Raw check scores are mapped against frozen clean `train_seen` (`< 2026-08-07`) reference quantiles so scores are strictly independent of batch composition and aligned with `backend/config.yaml` (`reject_below: 0.4`, `borderline_below: 0.7`).

## Commands

```powershell
# Contract, NaN-safety, cutoff isolation, avoid-list rejection, and evidence test
.\.venv\Scripts\python.exe -m auditor.smoke_test
```

## Reference Metrics (Pretest `< 2026-10-02`)

- **Batch independence:** `max |trust_single - trust_batch675| = 0.000000`
- **60-draw altered-creator test** (`50` creators, `10` altered, independent seeds):
  - `DEV 1000..1019`: `6.90 / 10` vs jump-rule `3.85` (`spike 60%`, `gap 52%`, `topic 98%`)
  - `HOLD 2000..2019`: `6.70 / 10` vs jump-rule `3.85` (`spike 60%`, `gap 48%`, `topic 95%`)
  - `FRESH 3000..3019`: `6.65 / 10` vs jump-rule `3.80` (`spike 65%`, `gap 40%`, `topic 95%`)
  - **Mean:** `6.75 / 10` vs jump-rule `3.83` (`+2.92 / 10`)
- **Real pretest distribution (`tuning_seen`, `n=675`, `18.29s`):** median `0.768` | `>=0.7`: `72.1%` | `0.4..0.7`: `15.3%` | `<0.4`: `12.6%`
- **Flag hygiene (`tuning_seen`):** `0` `view_spike` flags under `2.2x` or `rec_med < 250`, `0` `topic_shift` flags with `sim >= 0.62`, `0` missing evidence notes
- **Brief fit (`Sunscreen`, `thr=0.42`, `28d` window):** `150 / 675` matched, `138` on beauty/fashion (`92.0%` precision)
