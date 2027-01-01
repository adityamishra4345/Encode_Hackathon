# Spend It Right

We are team Mugiwara no Ichimi, and this is our project for the Live2.ai problem statement at EnCode 2027.

## What is this about?

Say you are a brand and you have ₹10 lakh to spend on creators. Who do you pick, and how many posts do you buy from each? Most of the time people just go for whoever has the most followers. We wanted to do better than that.

You write your brief in plain words (what you sell, who it's for, your budget, what to avoid), and the app suggests a plan. It tells you which creators to pick, how much to spend on each, how many views to expect (as a range, not one magic number) and why someone got rejected. You can then ask questions, change the budget and approve the plan.

One thing to keep in mind: past posts suggest what may work, they do not prove what will.

## How it works

There are three helpers that look at creators from different sides:

- **Influencer Intel** guesses how a creator's next posts may perform, based on their older posts.
- **Trend Scout** looks for topics that are growing.
- **Campaign Auditor** looks for things that seem off, like sudden view spikes.

A planner then takes all this and splits the budget, while sticking to limits such as the maximum share for one creator. An LLM (through Groq) helps with reading the brief and answering questions.

By the way, we don't use follower count in our prediction models. It is only used for pricing and for the "just pick the biggest" comparison.

## What's in the repo

| Folder | What's inside |
| --- | --- |
| `frontend/` | The website (React + Vite) |
| `backend/` | API, planner, database and backtests (Node, TypeScript, SQLite) |
| `backend/bridge/` | A small Python server that connects the API to our models |
| `ml/` | Influencer Intel, Trend Scout, topic matching and trained models |
| `auditor/` | Campaign Auditor checks |
| `data/data_note/` | How we collected the data, and the script to get it again |
| `report/` | Project notes |

## What you need

- Node.js 22.12 or newer
- Python 3.12 or newer (our ML versions were pinned on 3.14.5)
- A Groq API key, if you want live LLM answers
- YouTube Data API keys, only if you want to collect the data yourself

## Quick start (demo mode)

The easiest way to see the app. It runs on sample data, so you don't need any keys or Python.

```bash
git clone https://github.com/adityamishra4345/Encode_Hackathon.git
cd Encode_Hackathon/frontend
npm install
npm run dev
```

Open http://localhost:5173. The numbers you see here are made up and only show how the screens work.

## Running the frontend with the backend

Start the API first:

```bash
cd backend
npm install
npm run dev:api
```

It runs on port 8000. By default it uses fake creators and fake model outputs.

Now create a file called `frontend/.env` with this line:

```
VITE_USE_MOCK=false
```

Then run `npm run dev` inside `frontend/` again.

For live LLM answers, create `backend/.env`:

```
GROQ_API_KEY=your_key_here
```

Please never push your `.env` files.

## Using the real data and models

This part is **not fully working yet**. Please read "Known problems" below before you try it.

### 1. Set up Python

From the main project folder:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r backend/bridge/requirements.txt
pip install -r ml/requirements.txt
pip install torch sentence-transformers
```

The two requirement files ask for different NumPy versions. The second one wins, and that worked for the creator predictions when we tried it.

The last line is for topic matching, which uses the `paraphrase-multilingual-MiniLM-L12-v2` model. If you have an NVIDIA GPU, see `ml/topics/requirements.txt` for the exact versions we used.

### 2. Get the data

We don't keep YouTube data in the repo, only the list of channels and the script. Make `data/data_note/.env`:

```
API_1=your_youtube_key
API_2=another_key
API_3=one_more_key
```

A full run uses around 23,000 quota units, so you will likely need three keys.

```bash
cd data/data_note
pip install requests
python reproduce_dataset.py --seed channels_seed_final.csv --unseen-csv unseen_creators.csv --out-dir ../raw
cd ../..
python ml/prepare.py
python ml/build_trend_data.py
```

Your numbers may differ a bit from ours, because views keep changing and some videos get deleted.

### 3. Start everything

Terminal one, from the main folder with the venv active:

```bash
cd backend
uvicorn bridge.app:app --host 127.0.0.1 --port 8001
```

Terminal two:

```bash
cd backend
USE_STUBS=false npm run dev:api
```

On Windows PowerShell, run `$env:USE_STUBS="false"` first and then `npm run dev:api`.

Terminal three is the frontend, same as before.

## Testing

```bash
cd backend
npm test
npm run build
```

```bash
cd frontend
npm run build
npm run lint
```

For the auditor, run this from the main folder:

```bash
python -m auditor.smoke_test
```

## Known problems

We would rather tell you now than have you find out the hard way.

- The auditor is not connected to the backend properly. The `/audit` and `/fit` calls fail, so real mode can't build a full plan.
- The "Run Counterfactual Sim" button shows a fixed result. It does not calculate anything.
- `npm run dev` in `backend/` only works on Windows. Use `npm run dev:api` and start the bridge yourself.
- The Python requirement files don't list everything in one place.

## Data and fair use

We collected public data through the YouTube Data API v3 and follow its developer policies. Creator data is used only for this challenge. No outreach and no private profiling.

All the datasets, models, libraries and AI tools we used are listed in [DECLARATIONS.md](./DECLARATIONS.md).

If you want more detail, check [ml/README.md](./ml/README.md) and [data/data_note/README.md](./data/data_note/README.md).
