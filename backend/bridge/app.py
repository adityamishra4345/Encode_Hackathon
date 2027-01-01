from __future__ import annotations

import math
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Ensure repo root (Encode_Hackathon/) is on sys.path even when launched from backend/
REPO_ROOT = str(Path(__file__).resolve().parents[2])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Loaded during startup lifespan
_modules: dict[str, Any] = {}


def _load_modules() -> None:
    if _modules:
        return

    import auditor
    import ml.influencer as ml_influencer
    import ml.trend as ml_trend

    # Handle both ml.trend.topic_map and ml.topics.topic_mapper.topic_map
    if hasattr(ml_trend, "topic_map"):
        topic_map_fn = ml_trend.topic_map
    else:
        from ml.topics.topic_mapper import topic_map as topic_map_fn

    # Pre-warm MiniLM sentence-transformer matcher so first request doesn't time out
    try:
        from ml.topics.topic_mapper import _get_matcher

        _get_matcher()
    except Exception as exc:
        print(f"[bridge] Warning: topic matcher pre-warm skipped: {exc}")

    _modules["predict_creators"] = ml_influencer.predict_creators
    _modules["forecast"] = ml_trend.forecast
    _modules["topic_map"] = topic_map_fn
    _modules["audit"] = auditor.audit
    _modules["fit"] = auditor.fit


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _load_modules()
    yield


app = FastAPI(title="Spend It Right ML & Auditor Bridge", lifespan=lifespan)


class SnapshotRequest(BaseModel):
    as_of: str
    posts: list[dict[str, Any]]


class FitRequest(BaseModel):
    as_of: str
    brief: dict[str, Any]
    posts: list[dict[str, Any]]


def _to_dataframe(rows: list[dict[str, Any]]) -> pd.DataFrame:
    columns = ["post_id", "creator_id", "published_at", "title", "views", "collected_at"]
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows)
    for col in columns:
        if col not in df.columns:
            df[col] = np.nan if col == "views" else None
    df["views"] = pd.to_numeric(df["views"], errors="coerce").astype("float64")
    for ts_col in ("published_at", "collected_at"):
        dt = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        df[ts_col] = dt.dt.strftime("%Y-%m-%dT%H:%M:%SZ").where(dt.notna(), None)
    return df[columns]


def _parse_as_of_utc(as_of: str) -> pd.Timestamp:
    ts = pd.Timestamp(as_of)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _slice_recent_window(df: pd.DataFrame, as_of: str, days: int = 65) -> pd.DataFrame:
    """Keep only posts inside [as_of - days, as_of) for Trend Scout's 8-week window."""
    if df.empty:
        return df
    cutoff = _parse_as_of_utc(as_of)
    start = cutoff - pd.Timedelta(days=days)
    dt = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    return df.loc[dt.notna() & (dt >= start) & (dt < cutoff)].copy()


def _slice_latest_per_creator(df: pd.DataFrame, as_of: str, k: int = 20) -> pd.DataFrame:
    """Keep each creator's latest k posts before as_of (planner inspects last 10)."""
    if df.empty:
        return df
    cutoff = _parse_as_of_utc(as_of)
    dt = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    sub = df.loc[dt.notna() & (dt < cutoff)].copy()
    if sub.empty:
        return sub
    sub["_dt"] = dt.loc[sub.index]
    sub = sub.sort_values("_dt", ascending=False).groupby("creator_id", sort=False).head(k)
    return sub.drop(columns=["_dt"]).reset_index(drop=True)


def _sanitize(obj: Any) -> Any:
    """Ensure all numbers are finite Python natives so FastAPI & Zod never crash."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return 0.0 if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is pd.NA:
        return None
    return obj


def _result_to_records(res: Any) -> list[dict[str, Any]]:
    if isinstance(res, pd.DataFrame):
        records = res.to_dict(orient="records")
    elif isinstance(res, list):
        records = res
    else:
        raise ValueError(f"Unexpected return type from agent: {type(res)}")
    return _sanitize(records)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(req: SnapshotRequest) -> list[dict[str, Any]]:
    try:
        df = _to_dataframe(req.posts)
        out = _modules["predict_creators"](df, req.as_of)
        return _result_to_records(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/predict failed: {exc}") from exc


@app.post("/forecast")
def forecast(req: SnapshotRequest) -> list[dict[str, Any]]:
    try:
        df = _slice_recent_window(_to_dataframe(req.posts), req.as_of, days=65)
        out = _modules["forecast"](df, req.as_of)
        return _result_to_records(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/forecast failed: {exc}") from exc


@app.post("/topic-map")
def topic_map(req: SnapshotRequest) -> list[dict[str, Any]]:
    try:
        df = _slice_latest_per_creator(_to_dataframe(req.posts), req.as_of, k=20)
        out = _modules["topic_map"](df, req.as_of)
        return _result_to_records(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/topic-map failed: {exc}") from exc


@app.post("/audit")
def audit(req: SnapshotRequest) -> list[dict[str, Any]]:
    try:
        df = _to_dataframe(req.posts)
        out = _modules["audit"](df, req.as_of)
        return _result_to_records(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/audit failed: {exc}") from exc


@app.post("/fit")
def fit(req: FitRequest) -> list[dict[str, Any]]:
    try:
        df = _to_dataframe(req.posts)
        out = _modules["fit"](df, req.brief, req.as_of)
        return _result_to_records(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/fit failed: {exc}") from exc