import { getPricePerPost, type AppConfig } from "./config.js";
import type {
  Brief,
  CreatorRecord,
  FitRow,
  PostRecord,
  PredictionRow,
} from "./schemas.js";
import { addDays } from "./snapshot.js";

export interface EligibleCreator {
  creator: CreatorRecord;
  price_per_post_inr: number;
  is_mega: boolean;
  prediction: PredictionRow;
  recent_posts_count: number;
}

export interface EligibilityResult {
  eligible: EligibleCreator[];
  why_out: Map<string, string>;
}

export function evaluateEligibility(options: {
  creators: CreatorRecord[];
  snapshotPosts: PostRecord[];
  brief: Brief;
  asOf: string;
  predictions: PredictionRow[];
  fits: FitRow[];
  config: AppConfig;
  skipPriceFilter?: boolean | undefined;
}): EligibilityResult {
  const { creators, snapshotPosts, brief, asOf, predictions, fits, config } = options;

  const predByCreator = new Map<string, PredictionRow>();
  for (const p of predictions) predByCreator.set(p.creator_id, p);

  const fitByCreator = new Map<string, FitRow>();
  for (const f of fits) fitByCreator.set(f.creator_id, f);

  const excludedSet = new Set(brief.exclude_creator_ids);
  const windowStart = addDays(asOf, -config.eligibility.window_days);

  const recentCounts = new Map<string, number>();
  for (const post of snapshotPosts) {
    if (post.published_at >= windowStart && post.published_at < asOf) {
      recentCounts.set(post.creator_id, (recentCounts.get(post.creator_id) ?? 0) + 1);
    }
  }

  const maxCreatorBudget = brief.limits.max_share_per_creator * brief.budget_inr;
  const eligible: EligibleCreator[] = [];
  const why_out = new Map<string, string>();

  const sortedCreators = [...creators].sort((a, b) =>
    a.creator_id.localeCompare(b.creator_id)
  );

  for (const creator of sortedCreators) {
    const cid = creator.creator_id;
    const fitRow = fitByCreator.get(cid);
    if (!fitRow || !fitRow.fits) {
      why_out.set(cid, fitRow?.reason || "Does not fit campaign brief");
      continue;
    }

    const recentCount = recentCounts.get(cid) ?? 0;
    if (recentCount < config.eligibility.min_posts) {
      why_out.set(
        cid,
        `Inactive: ${recentCount} posts in last ${config.eligibility.window_days} days`
      );
      continue;
    }

    if (excludedSet.has(cid)) {
      why_out.set(cid, "Excluded by manager");
      continue;
    }

    const pred = predByCreator.get(cid);
    if (!pred) {
      why_out.set(cid, "not enough history");
      continue;
    }

    const price = getPricePerPost(creator.followers, config.rate_card);
    if (!options.skipPriceFilter && price > maxCreatorBudget) {
      why_out.set(cid, "Too expensive for share cap");
      continue;
    }

    eligible.push({
      creator,
      price_per_post_inr: price,
      is_mega: creator.followers >= config.mega_followers,
      prediction: pred,
      recent_posts_count: recentCount,
    });
  }

  return { eligible, why_out };
}