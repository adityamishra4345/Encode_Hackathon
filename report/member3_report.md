# Member 3 Report: Campaign Auditor & Frontend (1.5 pages)

## Campaign Auditor

- Filters histories to `published_at <= as_of` and ignores `post_id` or creator identity.
- Scores 14-day view spikes, longest inter-post gaps, and recent 5-title topic drift; sets `trust = 1 - worst_rank`.
- Evaluates brief fit with `fit()` using topics, avoid list, and a frozen threshold.

## Frontend

- Implements Brief, Confirm, Plan, Why, Chat, and Approve flows with `VITE_USE_MOCK=true` and `VITE_API_URL`.
- Displays 80% ranges in plain words, `meta` cost/speed, error/loading states, and `409` version-sync support.
- Replaces the full plan on updates without client-side math.

## Remaining Checks

- Run `run_benchmark()` on cleaned `posts.parquet` (target: >= 6/10 caught).
- Switch `VITE_USE_MOCK=false` against the live backend before Day 12 freeze.
