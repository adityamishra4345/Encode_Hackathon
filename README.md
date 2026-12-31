# Spend It Right

An AI campaign planning tool that converts a plain-language brand brief and budget into a constrained influencer allocation plan with expected view ranges, topic growth forecasts, creator trust checks, disagreement resolution, and interactive follow-up edits.

Team: **Mugiwara no Ichimi** (EnCode 2027, Live2.ai problem statement).

---

## Architecture

```
Browser (frontend/, port 5173)
        |  HTTP JSON (/api/v1)
        v
Backend API (backend/, port 8000)  -- HiGHS solver, Monte Carlo sim, SQLite, Groq LLM
        |  HTTP JSON
        v
Python Bridge (backend/bridge/app.py, port 8001)
        |-- ml.influencer.predict_creators(posts, as_of)
        |-- ml.trend.forecast(posts, as_of)
        |-- ml.topics.topic_mapper.topic_map(posts, as_of)
        |-- auditor.audit(posts, as_of)
        +-- auditor.fit(posts, brief, as_of)
```

| Folder | Component | Guide |
| --- | --- | --- |
| `ml/` | Data preparation, Topic Labeler (`124` topics), Trend Scout v2, Influencer Intel v2.1 | [ml/README.md](./ml/README.md) |
| `auditor/` | Campaign Auditor v4 (`audit`, `fit`) | [auditor/README.md](./auditor/README.md) |
| `backend/` | Fastify API, HiGHS planner, Groq LLM layer, FastAPI bridge, backtesting | [backend/README.md](./backend/README.md) |
| `frontend/` | React + Vite 6-step UI (`brief` -> `confirm` -> `plan` -> `why` -> `chat` -> `approve`) | [frontend/README.md](./frontend/README.md) |
| `data/` | Raw CSVs and processed parquet/CSV tables (gitignored) | `data/data_note/` |

---

## Setup

```powershell
# 1. Python virtual environment (repo root .venv)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/bridge/requirements.txt
# CPU-only PyTorch option (no CUDA GPU):
#   pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2. Environment files (never commit secrets)
Copy-Item backend\.env.example backend\.env     # set GROQ_API_KEY
Copy-Item frontend\.env.example frontend\.env.local

# 3. Node dependencies (Node 24 uses better-sqlite3 ^13.2.0)
cd backend; npm install
cd ..\frontend; npm install
```

Expected files in `data/processed/`: `creators.parquet`, `posts.parquet`, `creators.csv`, `posts.csv`, `topic_counts_pretest.parquet`, `topic_events_pretest.parquet`. Generate from raw CSVs with:

```powershell
python ml/prepare.py
```

---

## Run Locally

```powershell
# Option A: Backend API + Python bridge together, plus Frontend
cd backend; npm run dev
cd frontend; npm run dev -- --host 127.0.0.1 --port 5173

# Option B: 3 separate terminals
cd backend; ..\.venv\Scripts\python.exe -m uvicorn bridge.app:app --host 127.0.0.1 --port 8001
cd backend; npx tsx src/server.ts
cd frontend; npm run dev -- --host 127.0.0.1 --port 5173
```

Endpoints:
- UI: `http://127.0.0.1:5173/`
- Backend API: `http://127.0.0.1:8000/api/v1` (`GET /health`, `GET /meta`, `POST /briefs/parse`, `POST /plans`, `GET /plans/{id}`, `POST /plans/{id}/messages`, `POST /plans/{id}/approve`)
- Python Bridge: `http://127.0.0.1:8001` (`GET /health`, `POST /predict`, `POST /forecast`, `POST /topic-map`, `POST /audit`, `POST /fit`)

---

## Key Splits & Data Rules

From `ml/splits.json`:
- `tune_start`: `2026-08-07`
- `test_start`: `2026-10-02`
- `data_end`: `2026-11-27`
- `unseen_creator_ids`: `75` held-out creators (`seed: 42`)
- View lag: in single-snapshot exports (one distinct `collected_at`), views are visible for `published_at <= as_of - 7 days`. In multi-snapshot tables, views also require `collected_at < as_of`.
- `followers` and `price_per_post_inr` are used only for rate cards, baselines, and caps—never as ML inputs.

---

## Reference Model Specs & Metrics

| Component | Key Spec | Reference Result |
| --- | --- | --- |
| Topic Labeler | Offline MiniLM, `124` topics, `TOP_K = 3`, `MARGIN = 0.08`, guardrails | Tuning cov `42.91%`, unseen `36.30%`, `0` guardrail FPs |
| Trend Scout v2 | `ExtraTrees + LogReg(is_winner)` z-blend, `Ridge` anchor, `22` features | Tuning `6.20 / 10` (`CV54 = 6.093`, `50/50` beating baselines) |
| Influencer Intel v2.1 | CPU 4-model LightGBM blend (`L1x2 + Huber + ET`), 2-model CQR range | Creators `0.9309` / `1.0410`; Posts `0.8539` / `1.0101` (`78.6–83.1%` cov) |
| Campaign Auditor v4 | Batch-independent `train_seen` calibration, 3 causal checks + MiniLM `fit()` | 60-draw mean `6.75 / 10` vs jump-rule `3.83 / 10`; `fit()` `92.0%` prec (`0.42`) |

### Peak Memory (Full `471k`-Row Snapshot)

| Service | Port | Working Set | Peak Working Set | Private Commit |
| --- | ---: | ---: | ---: | ---: |
| Frontend (Vite) | `5173` | `106.6 MB` | `106.8 MB` | `134.2 MB` |
| Backend (Node / Fastify) | `8000` | `595.2 MB` | `1,257.1 MB` | `627.3 MB` |
| Python Bridge | `8001` | `1,982.1 MB` | `3,022.8 MB` | `5,858.7 MB` |
| **Combined** | — | **`2.68 GB`** | **`4.39 GB`** | `6.62 GB` |

---

## Testing Commands

### Pre-Freeze Verification

```powershell
# ML contracts, schemas, cutoffs, 7-day lag, determinism
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe ml/verify_contracts.py

# Campaign Auditor contracts, NaN safety, cutoff isolation, avoid-list rejection
.\.venv\Scripts\python.exe -m auditor.smoke_test

# Backend TypeScript check & unit tests (vitest runs with useStubs=true)
cd backend; npm run build; npm test

# Frontend production build & lint
cd frontend; npm run build; npm run lint
```

### Planner Tuning & Backtests

```powershell
cd backend
npm run tune             # tune planner parameters on tuning split only
npm run backtest         # 5-date spending plan backtest + baselines + ablation
npm run backtest:replay  # replay saved LLM decisions (zero live LLM calls)
```

### Post-Freeze Final Tests (Run Once After Freeze Commit ID Is Recorded)

1. Record the freeze commit: `git rev-parse HEAD`
2. **ML (`ml/`):** follow Section 5 of [ml/README.md](./ml/README.md) to evaluate frozen `trend_model.joblib` (5 weekly dates `2026-10-02` to `2026-10-30`), frozen `influencer_models.joblib` (`final_test_seen`, `final_test_unseen`, `3-post-only`), and the 200-post LLM baseline (`100` seen + `100` unseen, fixed seed, title + date + exact 10 allowed earlier view counts only).
3. **Campaign Auditor (`auditor/`):** run the 50-creator, 10-altered, 20-draw test against the jump-rule baseline (target `>= 6 / 10`).
4. **Spending Plan (`backend/`):**
   ```powershell
   cd backend; npm run backtest:final
   ```
5. **Report (`report/`):** up to 6 pages (`data 1, method 2, results & baselines 1.5, errors & limits 1, cost & speed 0.5`). Include the line: *"Past posts suggest what may work; they do not prove what will"*. Keep [DECLARATIONS.md](./DECLARATIONS.md) complete with every model, library, dataset, and AI coding tool used.
