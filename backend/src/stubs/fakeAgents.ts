import type {
  AuditRow,
  Brief,
  FitRow,
  ForecastRow,
  PostRecord,
  PredictionRow,
  TopicMapRow,
} from "../core/schemas.js";
import { createSeededRng, uniform } from "../core/random.js";

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1]! + sorted[mid]!) / 2 : sorted[mid]!;
}

export function stubPredictCreators(posts: PostRecord[], asOf: string): PredictionRow[] {
  const byCreator = new Map<string, PostRecord[]>();
  for (const p of posts) {
    const list = byCreator.get(p.creator_id) ?? [];
    list.push(p);
    byCreator.set(p.creator_id, list);
  }

  const rows: PredictionRow[] = [];
  for (const [creatorId, cPosts] of [...byCreator.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    const validViews = cPosts
      .filter((p) => Number.isFinite(p.views))
      .sort((a, b) => b.published_at.localeCompare(a.published_at))
      .slice(0, 10)
      .map((p) => p.views);

    if (validViews.length === 0) continue;

    const rng = createSeededRng("predict", creatorId, asOf);
    const logMid = uniform(rng, -0.3, 0.3);
    const logLow = logMid - uniform(rng, 0.3, 1.2);
    const logHigh = logMid + uniform(rng, 0.3, 1.2);
    const [sLow, sMid, sHigh] = [logLow, logMid, logHigh].sort((a, b) => a - b) as [
      number,
      number,
      number,
    ];

    rows.push({
      creator_id: creatorId,
      usual_result: Math.round(median(validViews)),
      log_low: sLow,
      log_mid: sMid,
      log_high: sHigh,
      history_posts: cPosts.length,
    });
  }

  return rows;
}

export function stubForecast(_posts: PostRecord[], asOf: string): ForecastRow[] {
  const rows: ForecastRow[] = [];
  for (let i = 1; i <= 50; i++) {
    const topicId = `t_${String(i).padStart(2, "0")}`;
    const rng = createSeededRng("forecast", topicId, asOf);
    rows.push({
      topic_id: topicId,
      label: `Topic ${i}`,
      growth: Number(uniform(rng, 0.6, 1.8).toFixed(4)),
    });
  }
  return rows;
}

export function stubTopicMap(posts: PostRecord[], asOf: string): TopicMapRow[] {
  const rows: TopicMapRow[] = [];
  for (const p of posts) {
    if (p.title === null) continue;
    const rng = createSeededRng("topic_map", p.post_id, asOf);
    const count = rng() < 0.5 ? 1 : 2;
    const first = 1 + Math.floor(rng() * 50);
    rows.push({ post_id: p.post_id, topic_id: `t_${String(first).padStart(2, "0")}` });
    if (count === 2) {
      let second = 1 + Math.floor(rng() * 50);
      if (second === first) second = (first % 50) + 1;
      rows.push({ post_id: p.post_id, topic_id: `t_${String(second).padStart(2, "0")}` });
    }
  }
  return rows;
}

export function stubAudit(posts: PostRecord[], asOf: string): AuditRow[] {
  const creatorIds = Array.from(new Set(posts.map((p) => p.creator_id))).sort();
  return creatorIds.map((creatorId) => {
    const rng = createSeededRng("audit", creatorId, asOf);
    const trust = Number(uniform(rng, 0, 1).toFixed(4));
    const flags: string[] = [];
    if (trust < 0.4) flags.push("view_spike");
    else if (trust < 0.7) flags.push("posting_gap");

    return {
      creator_id: creatorId,
      trust,
      flags,
      evidence: [],
    };
  });
}

export function stubFit(posts: PostRecord[], brief: Brief, asOf: string): FitRow[] {
  const creatorIds = Array.from(new Set(posts.map((p) => p.creator_id))).sort();
  const briefSig = `${brief.topics.join(",")}|${brief.avoid.join(",")}`;
  return creatorIds.map((creatorId) => {
    const rng = createSeededRng("fit", creatorId, asOf, briefSig);
    const fits = rng() < 0.7;
    return {
      creator_id: creatorId,
      fits,
      reason: fits ? "Matches brief topics" : "Off-topic for brief",
    };
  });
}