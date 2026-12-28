# Member 3 Report: Campaign Auditor and Frontend

## Campaign Auditor
- Uses posts with `published_at <= as_of` (UTC). Views are read only for posts at least 7 days older than `as_of` (PS appendix, rule 4).
- Ignores `post_id` and creator identity.
- Signals: highest 14-day median (2+ posts) over the creator's median; longest posting gap over the median gap; title-word drift in the last 5 posts.
- `trust = 1 - worst rank`; tied scores share the lowest rank. Creators with no earlier posts are not returned.
- `fit()` matches brief topics and the avoid list against the last 15 titles (word matching only, so it can miss paraphrases).

## Benchmark (synthetic data only)
60 generated creators, 60 posts each, seed 42, `as_of` 2026-12-01, problems planted as in the PS appendix.

| Draws | Auditor (of 10) | Jump baseline | Spike (of 3) | Gap (of 3) | Topic (of 4) |
|---|---|---|---|---|---|
| 5 | 7.6 | 3.0 | 1.4 | 3.0 | 3.2 |
| 20 | 7.15 | 3.0 | 1.15 | 3.0 | 3.0 |

These are not real-data results. The generator is simple and favours the gap and topic checks. An earlier 9.8/10 figure used a looser planting method and is withdrawn. Spikes are the weakest case.

## Frontend
- Brief, Confirm, Plan, Why, Chat, Approve. Plain CSS (Tailwind was referenced but not installed).
- Mock mode is the default; set `VITE_USE_MOCK=false` and `VITE_API_URL` for the live API. Mock creators and numbers are invented sample data.
- Shows each creator's 80% view range as a bar, evidence, all three agents' findings on disagreements, rejected creators, AI cost and time.
- The full plan is replaced on every update; 409 responses offer "Sync Latest Version".

## Pending
- Run the benchmark on real `posts.parquet` (20 draws not used for tuning).
- Test against the live backend, including request and response field names.
