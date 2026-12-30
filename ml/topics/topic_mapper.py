"""
Frozen Topic Mapper — exact Team Plan (p. 8) Python contract.

Contract:
    topic_map(posts, as_of) -> DataFrame(['post_id', 'topic_id']) or list[dict]

Guarantees:
1. Reads frozen `topics.csv` + `topic_prototypes.npy` (no duplicate thresholds.json).
2. Uses pinned HF revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42 (apache-2.0)
   with ZERO LLM calls at runtime.
3. Strictly excludes every post with published_at >= as_of (no future leakage).
4. Never caches by post_id — altered titles always produce fresh embeddings.
   Optional in-memory cache is keyed strictly by SHA-256(model_revision + title).
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional, Union

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROTO_PATH = SCRIPT_DIR / "topic_prototypes.npy"
DEFAULT_TOPICS_PATH = SCRIPT_DIR / "topics.csv"

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

# Deterministic multi-tag cap (keeps up to 3 close topics; eliminates 8-topic spillover)
TOP_K = 3
MARGIN = 0.08
MIN_ALNUM = 3

# Deterministic domain guardrails (NFKC applied only for regex checks; raw titles go to MiniLM)
FREE_FIRE_RE = re.compile(
    r"\bfree\s*fire\b|#freefire\b|\bm1887\b|\bmp40\b|\bwoodpecker\b|\bxm8\b|\bheadshot\s*rate\b|\bff\s+max\b",
    re.IGNORECASE,
)
BGMI_RE = re.compile(r"\bbgmi\b|#bgmi\b|\bbattlegrounds\s+mobile\b", re.IGNORECASE)
NFL_RE = re.compile(
    r"\bnfl\b|#nfl\b|\btouchdown\b|\bquarterback\b|\bsuper\s*bowl\b|\binterception\b|\braiders\b|\bpatriots\b|\bchiefs\b|\bcowboys\b|\bpackers\b",
    re.IGNORECASE,
)
SOCCER_RE = re.compile(
    r"\bsoccer\b|\befootball\b|#efootball\b|\bfifa\b|\buefa\b|\bchampions\s+league\b|\bpremier\s+league\b|\bla\s*liga\b|\bmessi\b|\bronaldo\b",
    re.IGNORECASE,
)


def _has_min_text(title: str, min_alnum: int = MIN_ALNUM) -> bool:
    cnt = 0
    for ch in title:
        if ch.isalnum():
            cnt += 1
            if cnt >= min_alnum:
                return True
    return False


def _apply_guardrails(titles: list[str], sims: np.ndarray, slug_to_col: dict[str, int]) -> np.ndarray:
    """Skip <3-alnum/emoji-only titles and disambiguate Free Fire/BGMI & NFL/Soccer."""
    out = sims.astype(np.float32, copy=True)
    n = len(titles)
    valid = np.zeros(n, dtype=bool)
    ff_only = np.zeros(n, dtype=bool)
    bgmi_only = np.zeros(n, dtype=bool)
    nfl_only = np.zeros(n, dtype=bool)
    soc_only = np.zeros(n, dtype=bool)
    for i, raw in enumerate(titles):
        t = unicodedata.normalize("NFKC", raw or "")
        if not _has_min_text(t):
            continue
        valid[i] = True
        hf, hb = bool(FREE_FIRE_RE.search(t)), bool(BGMI_RE.search(t))
        if hf and not hb:
            ff_only[i] = True
        elif hb and not hf:
            bgmi_only[i] = True
        hn, hs = bool(NFL_RE.search(t)), bool(SOCCER_RE.search(t))
        if hn and not hs:
            nfl_only[i] = True
        elif hs and not hn:
            soc_only[i] = True

    out[~valid, :] = -1e9
    cb = slug_to_col.get("bgmi_gameplay")
    cf = slug_to_col.get("free_fire_gameplay")
    if cb is not None and cf is not None:
        rm = out.max(axis=1)
        if ff_only.any():
            out[ff_only, cf] = np.maximum(out[ff_only, cf], rm[ff_only] + 0.01)
            out[ff_only, cb] = -1e9
        if bgmi_only.any():
            out[bgmi_only, cb] = np.maximum(out[bgmi_only, cb], rm[bgmi_only] + 0.01)
            out[bgmi_only, cf] = -1e9

    cs = slug_to_col.get("football_soccer")
    cn = slug_to_col.get("nfl_football")
    if cs is not None and cn is not None:
        rm = out.max(axis=1)
        if nfl_only.any():
            out[nfl_only, cn] = np.maximum(out[nfl_only, cn], rm[nfl_only] + 0.01)
            out[nfl_only, cs] = -1e9
        if soc_only.any():
            out[soc_only, cs] = np.maximum(out[soc_only, cs], rm[soc_only] + 0.01)
            out[soc_only, cn] = -1e9
    return out


def _parse_date_utc(val: Any) -> datetime:
    if isinstance(val, datetime):
        return val.astimezone(timezone.utc) if val.tzinfo else val.replace(tzinfo=timezone.utc)
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day, tzinfo=timezone.utc)
    s = str(val).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if len(s) == 10:
        return datetime(int(s[0:4]), int(s[5:7]), int(s[8:10]), tzinfo=timezone.utc)
    dt = datetime.fromisoformat(s)
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _content_key(title: str) -> str:
    return hashlib.sha256((MODEL_REV + "\n" + title).encode("utf-8")).hexdigest()


class Method5TopicMatcher:
    def __init__(
        self,
        proto_path: Union[str, Path] = DEFAULT_PROTO_PATH,
        topics_path: Union[str, Path] = DEFAULT_TOPICS_PATH,
        device: Optional[str] = None,
        batch_size: int = 512,
        enable_content_cache: bool = False,
    ) -> None:
        self.proto_path = Path(proto_path)
        self.topics_path = Path(topics_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.enable_content_cache = enable_content_cache
        self._cache: dict[str, np.ndarray] = {}

        rows = []
        with open(self.topics_path, "r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
        rows.sort(key=lambda r: r["topic_id"])

        self.topic_ids: list[str] = [r["topic_id"] for r in rows]
        self.slugs: list[str] = [r["slug"] for r in rows]
        self.slug_to_col: dict[str, int] = {s: i for i, s in enumerate(self.slugs)}
        self.labels: dict[str, str] = {r["topic_id"]: r["label"] for r in rows}
        row_idxs = [int(r["proto_row_index"]) for r in rows]
        self.thresholds = np.array([float(r["threshold"]) for r in rows], dtype=np.float32)

        full_proto = np.load(self.proto_path).astype(np.float32)
        self.proto_mat = full_proto[row_idxs]  # (K, 384)
        self.model = SentenceTransformer(MODEL_ID, revision=MODEL_REV, device=self.device)
        self._proto_t = torch.from_numpy(self.proto_mat.T).to(device=self.device, dtype=torch.float32)

    def encode_titles(self, titles: list[str]) -> np.ndarray:
        if not titles:
            return np.empty((0, self.proto_mat.shape[1]), dtype=np.float32)
        if not self.enable_content_cache:
            with torch.inference_mode():
                return self.model.encode(
                    titles,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ).astype(np.float32)

        keys = [_content_key(t) for t in titles]
        missing_pos, missing_texts = [], []
        for i, k in enumerate(keys):
            if k not in self._cache:
                missing_pos.append(i)
                missing_texts.append(titles[i])
        if missing_texts:
            with torch.inference_mode():
                new_embs = self.model.encode(
                    missing_texts,
                    batch_size=self.batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                ).astype(np.float32)
            for pos, vec in zip(missing_pos, new_embs):
                self._cache[keys[pos]] = vec
        return np.vstack([self._cache[k] for k in keys]).astype(np.float32)

    def score_titles(self, titles: list[str]) -> np.ndarray:
        if not titles:
            return np.empty((0, len(self.topic_ids)), dtype=np.float32)
        with torch.inference_mode():
            if not self.enable_content_cache:
                embs = self.model.encode(
                    titles,
                    batch_size=self.batch_size,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                return torch.matmul(embs.float(), self._proto_t).cpu().numpy()
            return self.encode_titles(titles) @ self.proto_mat.T

    def match_batch(self, post_ids: list[str], titles: list[str]) -> list[tuple[str, str]]:
        if not post_ids:
            return []
        sims = _apply_guardrails(titles, self.score_titles(titles), self.slug_to_col)
        n, k = sims.shape
        top1 = sims.max(axis=1, keepdims=True)
        cand = sims >= np.maximum(self.thresholds[None, :], top1 - MARGIN)
        if TOP_K < k:
            tk = np.argpartition(-sims, TOP_K - 1, axis=1)[:, :TOP_K]
            tm = np.zeros((n, k), dtype=bool)
            np.put_along_axis(tm, tk, True, axis=1)
            cand &= tm
        rows, cols = np.nonzero(cand)
        return [(post_ids[r], self.topic_ids[c]) for r, c in zip(rows.tolist(), cols.tolist())]


_DEFAULT_MATCHER: Optional[Method5TopicMatcher] = None


def _get_matcher(enable_content_cache: bool = False) -> Method5TopicMatcher:
    global _DEFAULT_MATCHER
    if _DEFAULT_MATCHER is None:
        _DEFAULT_MATCHER = Method5TopicMatcher(enable_content_cache=enable_content_cache)
    return _DEFAULT_MATCHER


def topic_map(posts: Any, as_of: Any = None, enable_content_cache: bool = False) -> Any:
    """
    Map posts strictly before `as_of` to frozen topic_ids.
    Accepts pandas.DataFrame or iterable of dicts.
    """
    matcher = _get_matcher(enable_content_cache=enable_content_cache)
    cutoff = _parse_date_utc(as_of) if as_of is not None else None
    is_df = hasattr(posts, "columns") and hasattr(posts, "itertuples")

    kept_ids: list[str] = []
    kept_titles: list[str] = []

    if is_df:
        cols = set(posts.columns)
        id_col = "post_id" if "post_id" in cols else "video_id"
        dt_col = "published_at" if "published_at" in cols else "published_at_utc"
        ids = posts[id_col].tolist()
        ttls = posts["title"].tolist()
        dts = posts[dt_col].tolist() if dt_col in cols else [None] * len(ids)
        for pid, dt_val, ttl in zip(ids, dts, ttls):
            if cutoff is not None and dt_val is not None and _parse_date_utc(dt_val) >= cutoff:
                continue
            kept_ids.append(str(pid))
            kept_titles.append("" if (ttl is None or ttl != ttl) else str(ttl))
        pairs = matcher.match_batch(kept_ids, kept_titles)
        import pandas as pd
        return pd.DataFrame(pairs, columns=["post_id", "topic_id"])

    rows_iter: Iterable[dict[str, Any]] = posts
    for row in rows_iter:
        if cutoff is not None:
            dt_val = row.get("published_at") or row.get("published_at_utc")
            if dt_val is not None and _parse_date_utc(dt_val) >= cutoff:
                continue
        pid = row.get("post_id") or row.get("video_id")
        ttl = row.get("title") or ""
        kept_ids.append(str(pid))
        kept_titles.append(str(ttl))
    pairs = matcher.match_batch(kept_ids, kept_titles)
    return [{"post_id": p, "topic_id": t} for p, t in pairs]


def run_self_tests() -> dict[str, Any]:
    sample = [
        {"post_id": "p1", "published_at": "2026-10-01", "title": "Best daily sunscreen SPF 50 skincare routine"},
        {"post_id": "p2", "published_at": "2026-10-01", "title": "BGMI intense 1v4 clutch gameplay mobile"},
        {"post_id": "p3", "published_at": "2026-10-02", "title": "Sunscreen post ON as_of date (must exclude)"},
        {"post_id": "p4", "published_at": "2026-10-05", "title": "Sunscreen post AFTER as_of date (must exclude)"},
        {"post_id": "p5", "published_at": "2026-10-01", "title": "👀👀"},
        {"post_id": "p6", "published_at": "2026-10-01", "title": "Garena Free Fire Max 1v4 headshot rank push gameplay"},
        {"post_id": "p7", "published_at": "2026-10-01", "title": "NFL Week 4 Chiefs touchdown quarterback highlight"},
    ]
    r1 = topic_map(sample, as_of="2026-10-02")
    assert all(x["post_id"] not in {"p3", "p4", "p5"} for x in r1), f"LEAK/emoji in cutoff test: {r1}"
    assert r1 == topic_map(sample, as_of="2026-10-02"), "Determinism check FAILED!"

    mutated = [dict(x) for x in sample]
    mutated[0]["title"] = "Tesla Cybertruck real world highway range test"
    r2 = topic_map(mutated, as_of="2026-10-02")
    p1_before = {x["topic_id"] for x in r1 if x["post_id"] == "p1"}
    p1_after = {x["topic_id"] for x in r2 if x["post_id"] == "p1"}
    p6_topics = {x["topic_id"] for x in r1 if x["post_id"] == "p6"}
    p7_topics = {x["topic_id"] for x in r1 if x["post_id"] == "p7"}
    assert 1 <= len(p1_before) <= TOP_K, f"TOP_K check FAILED: {p1_before}"
    assert "t_090" in p6_topics and "t_078" not in p6_topics, f"Free Fire guardrail FAILED: {p6_topics}"
    assert "t_122" in p7_topics and "t_120" not in p7_topics, f"NFL guardrail FAILED: {p7_topics}"
    assert p1_before != p1_after, f"CACHE BUG: mutated p1 stayed {p1_before}"

    cached = Method5TopicMatcher(enable_content_cache=True)
    assert cached.match_batch(["p1"], [sample[0]["title"]]) != cached.match_batch(["p1"], [mutated[0]["title"]])

    return {
        "cutoff_test_passed": True,
        "determinism_test_passed": True,
        "emoji_skip_test_passed": True,
        "top_k_3_test_passed": True,
        "guardrail_ff_nfl_test_passed": True,
        "altered_title_test_passed": True,
        "content_hash_cache_test_passed": True,
        "p1_before_topics": sorted(p1_before),
        "p1_after_topics": sorted(p1_after),
        "p6_free_fire_topics": sorted(p6_topics),
        "p7_nfl_topics": sorted(p7_topics),
    }


if __name__ == "__main__":
    print(json.dumps(run_self_tests(), indent=2))
