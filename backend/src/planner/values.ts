import type { AppConfig } from "../core/config.js";
import type { EligibleCreator } from "../core/eligibility.js";
import { normalPPF } from "../core/random.js";
import type {
  ForecastRow,
  PostRecord,
  TopicMapRow,
} from "../core/schemas.js";
import { addDays, diffDays } from "../core/snapshot.js";

export interface CreatorValues {
  creator_id: string;
  usual_result: number;
  log_low: number;
  log_mid: number;
  log_high: number;
  sL: number;
  sR: number;
  M: number;
  L: number;
  p: number[];       // length K (index 0 = k=1)
  trend_boost: number;
  v: number[];       // length K (index 0 = k=1)
}

const Z_GRID: Float64Array = (() => {
  const arr = new Float64Array(1000);
  for (let j = 0; j < 1000; j++) {
    const z = normalPPF((j + 0.5) / 1000);
    arr[j] = Math.max(-3, Math.min(3, z));
  }
  return arr;
})();

export function viewsFromLog(usual: number, y: number): number {
  return Math.max(0, (usual + 1) * Math.exp(y) - 1);
}

export function evalYFromZ(
  z: number,
  logMid: number,
  sL: number,
  sR: number
): number {
  return logMid + z * (z < 0 ? sL : sR);
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1]! + sorted[mid]!) / 2
    : sorted[mid]!;
}

export function computeUsualResult(creatorPosts: PostRecord[]): number {
  const valid = creatorPosts
    .filter((p) => Number.isFinite(p.views))
    .sort((a, b) => b.published_at.localeCompare(a.published_at))
    .slice(0, 10)
    .map((p) => p.views);
  return Math.round(median(valid));
}

export function computePublicationChances(
  creatorPosts: PostRecord[],
  asOf: string,
  maxPosts: number,
  config: AppConfig
): number[] {
  if (creatorPosts.length === 0) {
    return Array.from({ length: maxPosts }, () => 0);
  }

  const sortedAsc = [...creatorPosts].sort((a, b) =>
    a.published_at.localeCompare(b.published_at)
  );
  const firstPostDate = sortedAsc[0]!.published_at;
  const lastPostDate = sortedAsc[sortedAsc.length - 1]!.published_at;

  const windowDays = config.eligibility.window_days;
  const halfLife = config.publish.half_life_weeks;
  const numWindows = config.publish.windows;

  let weightSum = 0;
  const weightedHits = new Float64Array(maxPosts);

  for (let j = 0; j < numWindows; j++) {
    const winEnd = addDays(asOf, -7 * j);
    const winStart = addDays(winEnd, -windowDays);
    if (winStart < firstPostDate) continue;

    let count = 0;
    for (const p of sortedAsc) {
      if (p.published_at >= winStart && p.published_at < winEnd) {
        count++;
      }
    }

    const w = Math.pow(0.5, j / halfLife);
    weightSum += w;
    for (let k = 1; k <= maxPosts; k++) {
      if (count >= k) {
        weightedHits[k - 1] = weightedHits[k - 1]! + w;
      }
    }
  }

  // Dormancy factor
  let dorm = 1;
  if (sortedAsc.length >= 2) {
    const last20 = sortedAsc.slice(-20);
    const gaps: number[] = [];
    for (let i = 1; i < last20.length; i++) {
      gaps.push(diffDays(last20[i]!.published_at, last20[i - 1]!.published_at));
    }
    const g = median(gaps);
    const d = diffDays(asOf, lastPostDate);
    const limit = Math.max(2 * g, config.publish.dorm_min_days);
    dorm = d <= limit ? 1 : limit / Math.max(1, d);
  }

  const p: number[] = [];
  for (let k = 1; k <= maxPosts; k++) {
    const baseP = (weightedHits[k - 1]! + 0.5) / (weightSum + 1);
    p.push(baseP * dorm);
  }
  return p;
}

export function computeTrendBoost(
  creatorPosts: PostRecord[],
  forecasts: ForecastRow[] | null,
  topicMap: TopicMapRow[] | null,
  beta: number
): number {
  if (!forecasts || !topicMap || beta === 0) return 1;

  const growthByTopic = new Map<string, number>();
  for (const f of forecasts) {
    if (f.growth > 0) growthByTopic.set(f.topic_id, f.growth);
  }

  const topicsByPost = new Map<string, string[]>();
  for (const tm of topicMap) {
    const list = topicsByPost.get(tm.post_id) ?? [];
    list.push(tm.topic_id);
    topicsByPost.set(tm.post_id, list);
  }

  const last10 = [...creatorPosts]
    .sort((a, b) => b.published_at.localeCompare(a.published_at))
    .slice(0, 10);

  if (last10.length === 0) return 1;

  let sumMaxLogGrowth = 0;
  for (const post of last10) {
    const tids = topicsByPost.get(post.post_id);
    if (!tids || tids.length === 0) continue;

    let bestLogGrowth = Number.NEGATIVE_INFINITY;
    for (const tid of tids) {
      const g = growthByTopic.get(tid);
      if (g !== undefined && g > 0) {
        const lg = Math.log(g);
        if (lg > bestLogGrowth) bestLogGrowth = lg;
      }
    }
    if (Number.isFinite(bestLogGrowth)) {
      sumMaxLogGrowth += bestLogGrowth;
    }
  }

  const gRaw = sumMaxLogGrowth / last10.length;
  const gClipped = Math.max(-Math.LN2, Math.min(Math.LN2, gRaw));
  return Math.exp(beta * gClipped);
}

export function computePostValue(
  pIk: number,
  M: number,
  L: number,
  lambda: number,
  trendBoost: number
): number {
  return pIk * ((1 - lambda) * M + lambda * L) * trendBoost;
}

export function computeAllCreatorValues(options: {
  pool: EligibleCreator[];
  snapshotPosts: PostRecord[];
  asOf: string;
  maxPosts: number;
  forecasts: ForecastRow[] | null;
  topicMap: TopicMapRow[] | null;
  config: AppConfig;
  overrideMWithUsual?: boolean | undefined;
}): Map<string, CreatorValues> {
  const { pool, snapshotPosts, asOf, maxPosts, forecasts, topicMap, config } = options;

  const postsByCreator = new Map<string, PostRecord[]>();
  for (const post of snapshotPosts) {
    const list = postsByCreator.get(post.creator_id) ?? [];
    list.push(post);
    postsByCreator.set(post.creator_id, list);
  }

  const result = new Map<string, CreatorValues>();

  for (const item of pool) {
    const cid = item.creator.creator_id;
    const cPosts = postsByCreator.get(cid) ?? [];
    const usual = computeUsualResult(cPosts);

    const [logLow, logMid, logHigh] = [
      item.prediction.log_low,
      item.prediction.log_mid,
      item.prediction.log_high,
    ].sort((a, b) => a - b) as [number, number, number];

    const sL = (logMid - logLow) / 1.2816;
    const sR = (logHigh - logMid) / 1.2816;

    let M: number;
    if (options.overrideMWithUsual) {
      M = usual;
    } else {
      let sumViews = 0;
      for (let j = 0; j < Z_GRID.length; j++) {
        const y = evalYFromZ(Z_GRID[j]!, logMid, sL, sR);
        sumViews += viewsFromLog(usual, y);
      }
      M = sumViews / Z_GRID.length;
    }

    const L = viewsFromLog(usual, logLow);
    const p = computePublicationChances(cPosts, asOf, maxPosts, config);
    const trendBoost = computeTrendBoost(
      cPosts,
      forecasts,
      topicMap,
      config.planner.beta
    );

    const v = p.map((pIk) =>
      computePostValue(pIk, M, L, config.planner.lambda, trendBoost)
    );

    result.set(cid, {
      creator_id: cid,
      usual_result: usual,
      log_low: logLow,
      log_mid: logMid,
      log_high: logHigh,
      sL,
      sR,
      M,
      L,
      p,
      trend_boost: trendBoost,
      v,
    });
  }

  return result;
}