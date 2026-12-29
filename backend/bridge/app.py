"""
Thin FastAPI bridge (Section 4).
Converts JSON rows from TypeScript into pandas DataFrames, calls the Python
ml/ and auditor/ functions, and returns JSON rows. Contains no business logic.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Ensure repository root (containing ml/ and auditor/) is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

app = FastAPI(title="Spend It Right Python Bridge")


class BridgeRequest(BaseModel):
    posts: List[Dict[str, Any]]
    as_of: str


class FitRequest(BaseModel):
    posts: List[Dict[str, Any]]
    as_of: str
    brief: Dict[str, Any]


def _posts_to_df(posts: List[Dict[str, Any]]) -> pd.DataFrame:
    columns = ["post_id", "creator_id", "published_at", "title", "views", "collected_at"]
    if not posts:
        df = pd.DataFrame(columns=columns)
    else:
        df = pd.DataFrame(posts)
        for col in columns:
            if col not in df.columns:
                df[col] = None

    df["post_id"] = df["post_id"].astype(str)
    df["creator_id"] = df["creator_id"].astype(str)
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
    df["collected_at"] = pd.to_datetime(df["collected_at"], errors="coerce")
    # Missing views sent as null become float NaN
    df["views"] = pd.to_numeric(df["views"], errors="coerce").astype("float64")
    return df


def _to_json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        return None if (math.isnan(value) or math.isinf(value)) else float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, list):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    return value


def _normalize_output(result: Any) -> List[Dict[str, Any]]:
    if isinstance(result, pd.DataFrame):
        records = result.to_dict(orient="records")
    elif isinstance(result, list):
        records = result
    else:
        raise ValueError(f"Expected DataFrame or list from agent, got {type(result).__name__}")
    return [_to_json_safe(row) for row in records]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(req: BridgeRequest) -> List[Dict[str, Any]]:
    try:
        from ml.influencer import predict_creators

        df = _posts_to_df(req.posts)
        out = predict_creators(df, req.as_of)
        return _normalize_output(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/predict failed: {exc}") from exc


@app.post("/forecast")
def forecast(req: BridgeRequest) -> List[Dict[str, Any]]:
    try:
        from ml.trend import forecast as run_forecast

        df = _posts_to_df(req.posts)
        out = run_forecast(df, req.as_of)
        return _normalize_output(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/forecast failed: {exc}") from exc


@app.post("/topic-map")
def topic_map(req: BridgeRequest) -> List[Dict[str, Any]]:
    try:
        from ml.trend import topic_map as run_topic_map

        df = _posts_to_df(req.posts)
        out = run_topic_map(df, req.as_of)
        return _normalize_output(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/topic-map failed: {exc}") from exc


@app.post("/audit")
def audit(req: BridgeRequest) -> List[Dict[str, Any]]:
    try:
        from auditor import audit as run_audit

        df = _posts_to_df(req.posts)
        out = run_audit(df, req.as_of)
        return _normalize_output(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/audit failed: {exc}") from exc


@app.post("/fit")
def fit(req: FitRequest) -> List[Dict[str, Any]]:
    try:
        from auditor import fit as run_fit

        df = _posts_to_df(req.posts)
        out = run_fit(df, req.brief, req.as_of)
        return _normalize_output(out)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"/fit failed: {exc}") from exc