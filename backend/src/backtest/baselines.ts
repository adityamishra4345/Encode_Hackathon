import type { AppConfig } from "../core/config.js";
import type { EligibleCreator } from "../core/eligibility.js";
import type {
  Brief,
  CreatorRecord,
  PostRecord,
  PredictionRow,
  SplitDates,
} from "../core/schemas.js";
import { addDays } from "../core/snapshot.js";
import { computeUsualResult } from "../planner/values.js";

export interface BaselineRange {
  log_low: number;
  log_mid: number;
  log_high: number;
  sample_size: number;
}

export interface MostFollowedResult {
  postsByCreator: Map<string, number>;
  spent_inr: number;
  mega_count: number;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1]! + sorted[mid]!) / 2
    : sorted[mid]!;
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = p * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(sorted.length - 1, Math.ceil(idx));
  const frac = idx - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
}

/**
 * Section 8.2:
 * train_y = log((views + 1) / (usual_before + 1)) over training posts
 * (date < tune_start, seen creators, >= 10 earlier usable posts)
 * log_low = P10(train_y), log_mid = 0, log_high = P90(train_y)
 */
export function computeBaselineRange(
  posts: PostRecord[],
  splits: SplitDates,
  singleCollectionDate: boolean
): BaselineRange {
  const unseen = new Set(splits.unseen_creator_ids);
  const byCreator = new Map<string, PostRecord[]>();

  for (const p of posts) {
    if (unseen.has(p.creator_id)) continue;
    if (p.published_at >= splits.tune_start) continue;
    if (!Number.isFinite(p.views)) continue;
    const list = byCreator.get(p.creator_id) ?? [];
    list.push(p);
    byCreator.set(p.creator_id, list);
  }

  const trainY: number[] = [];

  for (const cPosts of byCreator.values()) {
    cPosts.sort(
      (a, b) =>
        a.published_at.localeCompare(b.published_at) ||
        a.post_id.localeCompare(b.post_id)
    );

    for (let i = 0; i < cPosts.length; i++) {
      const target = cPosts[i]!;
      const cutoff = singleCollectionDate ? addDays(target.published_at, -7) : null;

      const usableEarlier: number[] = [];
      for (let j = i - 1; j >= 0 && usableEarlier.length < 10; j--) {
        const earlier = cPosts[j]!;
        if (earlier.published_at >= target.published_at) continue;
        if (cutoff !== null) {
          if (earlier.published_at > cutoff) continue;
        } else {
          if (earlier.collected_at >= target.published_at) continue;
        }
        usableEarlier.push(earlier.views);
      }

      if (usableEarlier.length < 10) continue;

      const usualBefore = median(usableEarlier);
      const y = Math.log((target.views + 1) / (usualBefore + 1));
      if (Number.isFinite(y)) {
        trainY.push(y);
      }
    }
  }

  if (trainY.length === 0) {
    return { log_low: -0.5, log_mid: 0, log_high: 0.5, sample_size: 0 };
  }

  const rawLow = percentile(trainY, 0.1);
  const rawHigh = percentile(trainY, 0.9);
  const logLow = Math.min(rawLow, 0);
  const logHigh = Math.max(rawHigh, 0);

  return {
    log_low: logLow,
    log_mid: 0,
    log_high: logHigh,
    sample_size: trainY.length,
  };
}

export function buildBaselinePredictions(
  creators: CreatorRecord[],
  snapshotPosts: PostRecord[],
  range: BaselineRange
): PredictionRow[] {
  const byCreator = new Map<string, PostRecord[]>();
  for (const p of snapshotPosts) {
    const list = byCreator.get(p.creator_id) ?? [];
    list.push(p);
    byCreator.set(p.creator_id, list);
  }

  const rows: PredictionRow[] = [];
  for (const creator of creators) {
    const cPosts = byCreator.get(creator.creator_id) ?? [];
    const hasValidViews = cPosts.some((p) => Number.isFinite(p.views));
    if (!hasValidViews) continue;

    rows.push({
      creator_id: creator.creator_id,
      usual_result: computeUsualResult(cPosts),
      log_low: range.log_low,
      log_mid: 0,
      log_high: range.log_high,
      history_posts: cPosts.length,
    });
  }

  return rows;
}

/**
 * Section 17.4:
 * order eligible by followers desc, id asc
 * for pass in 1..max_posts:
 *   for c in order:
 *     buy one post if c has pass-1 posts, price fits remaining budget,
 *     spend stays within the share cap, and the mega limit holds
 */
export function runMostFollowedBaseline(options: {
  eligible: EligibleCreator[];
  brief: Brief;
  config: AppConfig;
}): MostFollowedResult {
  const { brief } = options;
  const maxPosts = brief.limits.max_posts_per_creator;
  const budget = brief.budget_inr;
  const maxShareSpend = brief.limits.max_share_per_creator * budget;
  const maxMega = brief.limits.max_mega_creators;

  const ordered = [...options.eligible].sort(
    (a, b) =>
      b.creator.followers - a.creator.followers ||
      a.creator.creator_id.localeCompare(b.creator.creator_id)
  );

  const postsByCreator = new Map<string, number>();
  const spentByCreator = new Map<string, number>();
  let totalSpent = 0;
  let megaCount = 0;

  for (let pass = 1; pass <= maxPosts; pass++) {
    for (const c of ordered) {
      const cid = c.creator.creator_id;
      const currentPosts = postsByCreator.get(cid) ?? 0;
      if (currentPosts !== pass - 1) continue;

      const price = c.price_per_post_inr;
      if (totalSpent + price > budget) continue;

      const currentSpend = spentByCreator.get(cid) ?? 0;
      if (currentSpend + price > maxShareSpend + 1e-9) continue;

      if (pass === 1 && c.is_mega && megaCount >= maxMega) continue;

      postsByCreator.set(cid, currentPosts + 1);
      spentByCreator.set(cid, currentSpend + price);
      totalSpent += price;
      if (pass === 1 && c.is_mega) megaCount++;
    }
  }

  return {
    postsByCreator,
    spent_inr: totalSpent,
    mega_count: megaCount,
  };
}