CREATE TABLE IF NOT EXISTS plans (
  plan_id TEXT NOT NULL,
  version INTEGER NOT NULL,
  status TEXT NOT NULL,
  as_of TEXT NOT NULL,
  brief_json TEXT NOT NULL,
  plan_json TEXT NOT NULL,
  data_hash TEXT NOT NULL,
  config_hash TEXT NOT NULL,
  created_at TEXT NOT NULL,
  approved_by TEXT,
  approved_at TEXT,
  PRIMARY KEY (plan_id, version)
);

CREATE TABLE IF NOT EXISTS agent_outputs (
  cache_key TEXT PRIMARY KEY,
  agent TEXT NOT NULL,
  output_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_cache (
  cache_key TEXT PRIMARY KEY,
  purpose TEXT NOT NULL,
  response_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_decisions (
  plan_id TEXT NOT NULL,
  version INTEGER NOT NULL,
  creator_id TEXT NOT NULL,
  decision TEXT NOT NULL,
  why TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_calls (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  plan_id TEXT,
  purpose TEXT NOT NULL,
  tokens_in INTEGER NOT NULL,
  tokens_out INTEGER NOT NULL,
  cost_inr REAL NOT NULL,
  seconds REAL NOT NULL,
  created_at TEXT NOT NULL
);