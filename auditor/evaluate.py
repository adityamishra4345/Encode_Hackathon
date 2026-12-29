from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .checks import audit_creator, filter_posts_as_of


def coverage_80_rate(
    actuals: Sequence[float],
    lows: Sequence[float],
    highs: Sequence[float],
) -> float:
    """Fraction of actual values that fall inside [low, high] (target ~0.80)."""
    if not actuals or not (len(actuals) == len(lows) == len(highs)):
        return 0.0
    hits = sum(
        1 for y, lo, hi in zip(actuals, lows, highs) if float(lo) <= float(y) <= float(hi)
    )
    return round(hits / len(actuals), 4)


def mae_and_mape(
    actuals: Sequence[float],
    preds: Sequence[float],
) -> dict[str, float]:
    """Compute MAE and symmetric/safe MAPE for point forecasts."""
    if not actuals or len(actuals) != len(preds):
        return {"mae": 0.0, "mape": 0.0}
    abs_errs = [abs(float(y) - float(p)) for y, p in zip(actuals, preds)]
    pct_errs = [
        abs(float(y) - float(p)) / max(abs(float(y)), 1.0)
        for y, p in zip(actuals, preds)
    ]
    return {
        "mae": round(sum(abs_errs) / len(abs_errs), 2),
        "mape": round(sum(pct_errs) / len(pct_errs), 4),
    }


def evaluate_creators(
    creators: Iterable[Mapping[str, object]],
    posts_by_creator: Mapping[str, Sequence[Mapping[str, object]]],
    as_of: str,
    spike_ratio: float = 5.0,
) -> list[dict[str, object]]:
    """Audit every creator using only posts at or before as_of."""
    results: list[dict[str, object]] = []
    for creator in creators:
        cid = str(creator.get("creator_id") or "")
        posts = posts_by_creator.get(cid, ())
        eligible = filter_posts_as_of(posts, as_of=as_of)
        report = audit_creator(creator, eligible, as_of=as_of, spike_ratio=spike_ratio)
        report["eligible_post_count"] = len(eligible)
        results.append(report)
    return results
def evaluate_plan_constraints(
    plan: Mapping[str, object],
) -> list[str]:
    """Verify budget, share cap, creator count, mega cap, and post cap."""
    violations: list[str] = []
    brief = plan.get("brief") or {}
    limits = brief.get("limits") or {}
    creators = list(plan.get("creators") or [])
    budget = float(brief.get("budget_inr") or 0.0)
    spent = float(plan.get("spent_inr") or 0.0)

    if budget > 0 and spent > budget:
        violations.append(f"budget_exceeded:{spent}>{budget}")

    min_creators = int(limits.get("min_creators") or 0)
    if len(creators) < min_creators:
        violations.append(f"min_creators:{len(creators)}<{min_creators}")

    max_mega = int(limits.get("max_mega_creators") or 999)
    mega_count = sum(1 for c in creators if float(c.get("followers") or 0) >= 1_000_000)
    if mega_count > max_mega:
        violations.append(f"max_mega_creators:{mega_count}>{max_mega}")

    max_posts = int(limits.get("max_posts_per_creator") or 999)
    max_share = float(limits.get("max_share_per_creator") or 1.0)
    for c in creators:
        cid = str(c.get("creator_id") or "unknown")
        posts = int(c.get("posts") or 0)
        amount = float(c.get("amount_inr") or 0.0)
        if posts > max_posts:
            violations.append(f"max_posts:{cid}:{posts}>{max_posts}")
        if budget > 0 and (amount / budget) > (max_share + 1e-9):
            violations.append(f"max_share:{cid}:{amount / budget:.3f}>{max_share}")

    return violations


def run_benchmark(
    dataset_path: str | Path,
    as_of: str = "2026-10-01",
    spike_ratio: float = 5.0,
) -> dict[str, object]:
    """Load a JSON benchmark fixture and return coverage, error, and audit metrics."""
    path = Path(dataset_path)
    payload = json.loads(path.read_text(encoding="utf-8"))

    creators = payload.get("creators") or []
    posts_by_creator = payload.get("posts_by_creator") or {}
    forecasts = payload.get("forecasts") or []

    actuals = [float(f["actual"]) for f in forecasts if "actual" in f]
    lows = [float(f["low"]) for f in forecasts if "low" in f]
    highs = [float(f["high"]) for f in forecasts if "high" in f]
    mids = [float(f["mid"]) for f in forecasts if "mid" in f]

    coverage = coverage_80_rate(actuals, lows, highs)
    errors = mae_and_mape(actuals, mids)
    audits = evaluate_creators(creators, posts_by_creator, as_of=as_of, spike_ratio=spike_ratio)

    flagged_count = sum(1 for a in audits if a.get("flags"))
    finite_check = all(math.isfinite(float(a["trust"])) for a in audits)

    return {
        "as_of": as_of,
        "creators_audited": len(audits),
        "creators_flagged": flagged_count,
        "coverage_80": coverage,
        "coverage_gap_from_target": round(abs(coverage - 0.80), 4),
        "mae": errors["mae"],
        "mape": errors["mape"],
        "trust_scores_finite": finite_check,
        "audits": audits,
    }
