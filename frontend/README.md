# `frontend/` — Spend It Right Web App

React + Vite 6-step campaign planning interface: `brief` -> `confirm` -> `plan` -> `why` -> `chat` -> `approve`.

## Setup & Run

```powershell
Copy-Item .env.example .env.local
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

## Configuration (`frontend/.env.local`)

- `VITE_USE_MOCK`: defaults to `false` (calls backend API via Vite `/api/v1` proxy). Set `true` only to display offline sample JSON.
- `VITE_API_BASE_URL`: defaults to `/api/v1`.

## Screens & API Wiring

| Step | Content | API Call |
| --- | --- | --- |
| `brief` | Plain-language brief box & sample presets | `POST /briefs/parse` |
| `confirm` | Editable brand, goal, topics, avoid list, budget, and limits | `POST /plans` |
| `plan` | Creator cards, expected-view range bars, spend donut, trust meters | `GET /plans/{plan_id}` |
| `why` | Live `plan.disagreements`, `plan.rejected`, trust gauge, and `plan.would_change_if` | From `Plan` JSON |
| `chat` | Follow-up questions and live budget/limit edits with full-plan replacement | `POST /plans/{plan_id}/messages` |
| `approve` | Allocation ledger and sign-off (`409 OLD_VERSION` sync handling) | `POST /plans/{plan_id}/approve` |

## Commands

```powershell
npm run build   # production Vite bundle
npm run lint    # oxlint
```
