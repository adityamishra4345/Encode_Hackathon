# `backend/` — API, Planner, LLM & Python Bridge

Node.js / Fastify API (`port 8000`) with HiGHS integer optimization, Monte Carlo portfolio simulation, SQLite persistence, Groq LLM orchestration, and FastAPI bridge (`port 8001`).

## Setup & Run

```powershell
Copy-Item .env.example .env     # set GROQ_API_KEY
npm install                     # better-sqlite3 ^13.2.0
pip install -r bridge/requirements.txt
npm run dev                     # starts API (8000) + root .venv bridge (8001)
```

Separate terminals:

```powershell
..\.venv\Scripts\python.exe -m uvicorn bridge.app:app --host 127.0.0.1 --port 8001
npx tsx src/server.ts
```

## Configuration (`backend/.env` & `config.yaml`)

- `GROQ_API_KEY`: required for live brief parsing, borderline disagreement review, and chat replies.
- `USE_STUBS`: defaults to `false` (real data and Python bridge). Set `true` only for stub demos.
- `DATA_DIR`: defaults to `../data/processed`.
- `BRIDGE_URL`: defaults to `http://127.0.0.1:8001`.
- `BRIDGE_TIMEOUT_MS`: defaults to `180000`.
- `DB_PATH`: defaults to `./spend_it_right.db`.
- Planner rules (`config.yaml`): `trust_mode: absolute`, `reject_below: 0.4`, `borderline_below: 0.7`, `draws: 10000`, `rho: 0.3`, `lambda: 0.3`.

## API Endpoints (`/api/v1`)

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Health check |
| `GET` | `/meta` | Dataset counts, stub flag, eval dates |
| `POST` | `/briefs/parse` | Parse plain-text brief into structured `Brief` JSON |
| `POST` | `/plans` | Build plan (`Plan` JSON) for `brief` and `as_of` |
| `GET` | `/plans/{plan_id}` | Fetch latest saved version |
| `POST` | `/plans/{plan_id}/messages` | Answer questions or rebuild plan with updated limits/budget |
| `POST` | `/plans/{plan_id}/approve` | Approve current version (`409 OLD_VERSION` on stale version) |

## Bridge Windowing (`bridge/app.py`)

- Normalizes `published_at` and `collected_at` to UTC ISO strings in `_to_dataframe()`.
- Slices `/forecast` input to `[as_of - 65 days, as_of)` (Trend Scout's 56-day window + buffer).
- Slices `/topic-map` input to each creator's latest `20` posts before `as_of` (planner inspects latest `10`).
- Skips `/fit` automatically when `agentsOn.auditor` is `false`.

## Commands

```powershell
npm run build            # tsc --noEmit
npm test                 # vitest run (7 files, 27 tests on stubs)
npm run tune             # tune planner hyperparameters on tuning split only
npm run backtest         # 5-date spending plan backtest + baselines + ablation
npm run backtest:replay  # deterministic replay mode (zero live LLM calls)
npm run backtest:final   # single-shot final spending test (--final --replay)
```
