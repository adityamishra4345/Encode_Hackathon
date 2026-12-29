import type { AppConfig } from "../core/config.js";
import { evaluateEligibility, type EligibleCreator } from "../core/eligibility.js";
import type {
  AuditRow,
  Brief,
  CreatorRecord,
  Disagreement,
  Evidence,
  FitRow,
  ForecastRow,
  PostRecord,
  PredictionRow,
  Rejected,
  TopicMapRow,
} from "../core/schemas.js";
import { formatInr } from "../llm/guard.js";
import { classifyConflicts, type RulesSolveResult } from "./rules.js";
import { simulatePlan, type SimulationResult } from "./simulate.js";
import { solveMainPlan } from "./solver.js";
import {
  computeAllCreatorValues,
  computePostValue,
  computePublicationChances,
  computeUsualResult,
  type CreatorValues,
} from "./values.js";

export interface ExplanationResult {
  reasonsByCreator: Map<string, string[]>;
  evidenceByCreator: Map<string, Evidence[]>;
  rejected: Rejected[];
  disagreements: Disagreement[];
  wouldChangeIf: string[];
}

const RISE_PERCENTAGES = [5, 10, 20, 35, 50, 100] as const;

function buildPostIndex(posts: PostRecord[]): Map<string, PostRecord[]> {
  const map = new Map<string, PostRecord[]>();
  for (const p of posts) {
    const list = map.get(p.creator_id) ?? [];
    list.push(p);
    map.set(p.creator_id, list);
  }
  for (const list of map.values()) {
    list.sort(
      (a, b) =>
        b.published_at.localeCompare(a.published_at) ||
        a.post_id.localeCompare(b.post_id)
    );
  }
  return map;
}

function buildTopicMaps(
  forecasts: ForecastRow[] | null,
  topicMap: TopicMapRow[] | null
): {
  growthByTopic: Map<string, number>;
  topicsByPost: Map<string, string[]>;
} {
  const growthByTopic = new Map<string, number>();
  if (forecasts) {
    for (const f of forecasts) growthByTopic.set(f.topic_id, f.growth);
  }
  const topicsByPost = new Map<string, string[]>();
  if (topicMap) {
    for (const tm of topicMap) {
      const list = topicsByPost.get(tm.post_id) ?? [];
      list.push(tm.topic_id);
      topicsByPost.set(tm.post_id, list);
    }
  }
  return { growthByTopic, topicsByPost };
}

function truncateTitle(title: string | null): string {
  if (!title || title.trim() === "") return "Recent post";
  const trimmed = title.trim();
  return trimmed.length <= 80 ? trimmed : trimmed.slice(0, 80);
}

function mapsEqual(a: Map<string, number>, b: Map<string, number>): boolean {
  if (a.size !== b.size) return false;
  for (const [k, v] of a.entries()) {
    if (b.get(k) !== v) return false;
  }
  return true;
}

/**
 * Section 13.1: Up to 3 templated reasons from facts only + up to 3 real post evidence items.
 */
function buildReasonsAndEvidence(options: {
  selectedIds: string[];
  values: Map<string, CreatorValues>;
  postsByCreator: Map<string, PostRecord[]>;
  auditByCreator: Map<string, AuditRow>;
  growthByTopic: Map<string, number>;
  topicsByPost: Map<string, string[]>;
  hasTrends: boolean;
  hasAudit: boolean;
  config: AppConfig;
}): {
  reasonsByCreator: Map<string, string[]>;
  evidenceByCreator: Map<string, Evidence[]>;
} {
  const reasonsByCreator = new Map<string, string[]>();
  const evidenceByCreator = new Map<string, Evidence[]>();

  for (const cid of options.selectedIds) {
    const val = options.values.get(cid);
    const cPosts = options.postsByCreator.get(cid) ?? [];
    const last10 = cPosts.slice(0, 10);
    const auditRow = options.auditByCreator.get(cid);

    const reasons: string[] = [];
    const risingPosts: PostRecord[] = [];

    if (val && val.log_mid > 0) {
      reasons.push("Predicted to beat usual result");
    }

    if (options.hasTrends) {
      for (const p of last10) {
        const tids = options.topicsByPost.get(p.post_id) ?? [];
        const hasRising = tids.some(
          (t) => (options.growthByTopic.get(t) ?? 0) > options.config.rules.growth_above
        );
        if (hasRising) risingPosts.push(p);
      }
      if (risingPosts.length > 0) {
        reasons.push("Active in a rising topic");
      }
    }

    if (
      options.hasAudit &&
      auditRow &&
      auditRow.trust >= options.config.rules.borderline_below &&
      auditRow.flags.length === 0
    ) {
      reasons.push("High trust score with no audit flags");
    }

    if (val && (val.p[0] ?? 0) >= 0.75) {
      reasons.push("Posts regularly");
    }

    const finalReasons =
      reasons.length > 0 ? reasons.slice(0, 3) : ["Good expected views for the price"];
    reasonsByCreator.set(cid, finalReasons);

    // Select up to 3 real post IDs supporting the reasons
    const chosenPosts: PostRecord[] = [];
    const seenPostIds = new Set<string>();

    const pushUnique = (list: PostRecord[]) => {
      for (const p of list) {
        if (chosenPosts.length >= 3) break;
        if (seenPostIds.has(p.post_id)) continue;
        seenPostIds.add(p.post_id);
        chosenPosts.push(p);
      }
    };

    pushUnique(risingPosts.filter((p) => p.title !== null));
    pushUnique(last10.filter((p) => p.title !== null && Number.isFinite(p.views)));
    pushUnique(last10.filter((p) => p.title !== null));
    pushUnique(last10);

    evidenceByCreator.set(
      cid,
      chosenPosts.slice(0, 3).map((p) => ({
        type: "post",
        id: p.post_id,
        note: truncateTitle(p.title),
      }))
    );
  }

  return { reasonsByCreator, evidenceByCreator };
}

/**
 * Section 13.2: Top 5 unchosen creators by p_i1 * M_i with priority reason:
 * why_out -> trust or rule decision (with audit flags) -> "Other choices gave more value for the budget".
 */
function buildRejectedList(options: {
  allCreators: CreatorRecord[];
  selectedSet: Set<string>;
  values: Map<string, CreatorValues>;
  whyOut: Map<string, string>;
  caps: Map<string, number>;
  disagreements: Disagreement[];
  auditByCreator: Map<string, AuditRow>;
  postsByCreator: Map<string, PostRecord[]>;
  asOf: string;
  brief: Brief;
  config: AppConfig;
}): Rejected[] {
  const K = options.brief.limits.max_posts_per_creator;
  const disagreementByCreator = new Map(
    options.disagreements.map((d) => [d.creator_id, d])
  );

  const scored: Array<{ creator: CreatorRecord; score: number }> = [];

  for (const creator of options.allCreators) {
    const cid = creator.creator_id;
    if (options.selectedSet.has(cid)) continue;

    let score = 0;
    const val = options.values.get(cid);
    if (val) {
      score = (val.p[0] ?? 0) * val.M;
    } else {
      const cPosts = options.postsByCreator.get(cid) ?? [];
      if (cPosts.length > 0) {
        const p = computePublicationChances(cPosts, options.asOf, 1, options.config);
        const usual = computeUsualResult(cPosts);
        score = (p[0] ?? 0) * usual;
      }
    }

    scored.push({ creator, score });
  }

  scored.sort(
    (a, b) =>
      b.score - a.score ||
      a.creator.creator_id.localeCompare(b.creator.creator_id)
  );

  return scored.slice(0, 5).map(({ creator }) => {
    const cid = creator.creator_id;
    const auditRow = options.auditByCreator.get(cid);
    const flagsSuffix =
      auditRow && auditRow.flags.length > 0
        ? ` (flags: ${auditRow.flags.join(", ")})`
        : "";

    let reason: string;
    const outReason = options.whyOut.get(cid);
    const disag = disagreementByCreator.get(cid);
    const cap = options.caps.get(cid);

    if (outReason) {
      reason = outReason;
    } else if (disag) {
      reason = `Rule decision (${disag.decision}): ${disag.why}${flagsSuffix}`;
    } else if (cap !== undefined && cap < K) {
      reason =
        cap === 0
          ? `Rejected by trust or disagreement rule${flagsSuffix}`
          : `Capped to ${cap} post by trust or disagreement rule${flagsSuffix}`;
    } else {
      reason = "Other choices gave more value for the budget";
    }

    return {
      creator_id: cid,
      name: creator.name,
      reason,
      trust: auditRow ? auditRow.trust : null,
    };
  });
}

/**
 * Section 13.3: For each capped creator that appears in the uncapped solve,
 * re-solve with only that creator's cap removed, simulate both, and append
 * a sign-based impact sentence (without digits; "on paper" for low-trust creators).
 */
async function enrichDisagreementsWithImpact(options: {
  disagreements: Disagreement[];
  rulesRes: RulesSolveResult;
  pool: EligibleCreator[];
  values: Map<string, CreatorValues>;
  brief: Brief;
  config: AppConfig;
  withCapSim: SimulationResult;
  auditByCreator: Map<string, AuditRow>;
}): Promise<Disagreement[]> {
  const K = options.brief.limits.max_posts_per_creator;
  const nameById = new Map(options.pool.map((e) => [e.creator.creator_id, e.creator.name]));
  const withCapPosts = options.rulesRes.solved.postsByCreator;

  const enriched: Disagreement[] = [];

  for (const d of options.disagreements) {
    const cid = d.creator_id;
    const currentCap = options.rulesRes.caps.get(cid) ?? K;

    if (!options.rulesRes.uncappedSelected.has(cid) || currentCap >= K) {
      enriched.push({ ...d });
      continue;
    }

    const liftedCaps = new Map(options.rulesRes.caps);
    liftedCaps.set(cid, K);

    try {
      const withoutCapSolved = await solveMainPlan({
        pool: options.pool,
        values: options.values,
        brief: options.brief,
        config: options.config,
        caps: liftedCaps,
      });

      let viewsTraded = 0;
      let downsideChange = 0;
      const replacements: string[] = [];

      if (!mapsEqual(withoutCapSolved.postsByCreator, withCapPosts)) {
        const withoutCapSim = simulatePlan({
          postsByCreator: withoutCapSolved.postsByCreator,
          values: options.values,
          config: options.config,
        });

        viewsTraded = Math.round(withoutCapSim.totalMean - options.withCapSim.totalMean);
        downsideChange = Math.round(options.withCapSim.totalP10 - withoutCapSim.totalP10);

        for (const [otherId, countWithCap] of withCapPosts.entries()) {
          const countWithoutCap = withoutCapSolved.postsByCreator.get(otherId) ?? 0;
          if (countWithCap > countWithoutCap) {
            replacements.push(nameById.get(otherId) ?? otherId);
          }
        }
        replacements.sort();
      }

      const auditRow = options.auditByCreator.get(cid);
      const isLowTrust =
        d.decision === "rejected" ||
        (auditRow !== undefined && auditRow.trust < options.config.rules.borderline_below);
      const onPaper = isLowTrust ? " on paper" : "";

      const viewsPart =
        viewsTraded > 0
          ? `This cap traded expected views${onPaper}`
          : viewsTraded < 0
            ? `This cap increased expected views${onPaper}`
            : `This cap kept expected views unchanged${onPaper}`;

      const downsidePart =
        downsideChange > 0
          ? "while improving downside protection"
          : downsideChange < 0
            ? "with lower downside protection"
            : "with unchanged downside protection";

      const cleanReplacementNames = replacements.filter((name) => !/\d/.test(name));
      const replPart =
        replacements.length === 0
          ? "."
          : cleanReplacementNames.length > 0
            ? `; budget shifted to ${cleanReplacementNames.slice(0, 3).join(", ")}.`
            : "; budget shifted to alternative creators.";

      const impactSentence = `${viewsPart} ${downsidePart}${replPart}`;
      const baseWhy = d.why.trim().endsWith(".") ? d.why.trim() : `${d.why.trim()}.`;

      enriched.push({
        ...d,
        why: `${baseWhy} ${impactSentence}`,
      });
    } catch {
      enriched.push({ ...d });
    }
  }

  return enriched;
}

/**
 * Section 13.4: Up to 3 real counterfactual reruns.
 */
async function buildWouldChangeIf(options: {
  allCreators: CreatorRecord[];
  pool: EligibleCreator[];
  values: Map<string, CreatorValues>;
  rulesRes: RulesSolveResult;
  snapshotPosts: PostRecord[];
  brief: Brief;
  asOf: string;
  predictions: PredictionRow[];
  trends: ForecastRow[] | null;
  topics: TopicMapRow[] | null;
  audit: AuditRow[] | null;
  fit: FitRow[];
  config: AppConfig;
  overrideMWithUsual?: boolean | undefined;
}): Promise<string[]> {
  const { brief, config, pool, values, rulesRes } = options;
  const K = brief.limits.max_posts_per_creator;
  const selectedSet = new Set(rulesRes.solved.postsByCreator.keys());
  const auditByCreator = new Map((options.audit ?? []).map((a) => [a.creator_id, a]));
  const items: string[] = [];

  // 1. Highest-value trust-rejected creator
  const trustRejected = pool
    .filter((e) => {
      const cid = e.creator.creator_id;
      if (selectedSet.has(cid)) return false;
      if ((rulesRes.caps.get(cid) ?? K) !== 0) return false;
      const auditRow = auditByCreator.get(cid);
      return auditRow !== undefined && auditRow.trust < config.rules.borderline_below;
    })
    .sort((a, b) => {
      const va = values.get(a.creator.creator_id)!;
      const vb = values.get(b.creator.creator_id)!;
      return (
        (vb.p[0] ?? 0) * vb.M - (va.p[0] ?? 0) * va.M ||
        a.creator.creator_id.localeCompare(b.creator.creator_id)
      );
    });

  if (trustRejected.length > 0) {
    const topRejected = trustRejected[0]!;
    const cid = topRejected.creator.creator_id;
    const liftedCaps = new Map(rulesRes.caps);
    liftedCaps.set(cid, K);
    try {
      const res = await solveMainPlan({
        pool,
        values,
        brief,
        config,
        caps: liftedCaps,
      });
      if (res.postsByCreator.has(cid)) {
        items.push(
          `${topRejected.creator.name} posts normally again and passes the trust check`
        );
      }
    } catch {
      // ignore if infeasible
    }
  }

  // 2. Highest-value unchosen eligible creator (cap > 0):
  // Binary search over [5, 10, 20, 35, 50, 100]% (monotonic in M and L)
  const unchosenEligible = pool
    .filter((e) => {
      const cid = e.creator.creator_id;
      return !selectedSet.has(cid) && (rulesRes.caps.get(cid) ?? K) > 0;
    })
    .sort((a, b) => {
      const va = values.get(a.creator.creator_id)!;
      const vb = values.get(b.creator.creator_id)!;
      return (
        (vb.p[0] ?? 0) * vb.M - (va.p[0] ?? 0) * va.M ||
        a.creator.creator_id.localeCompare(b.creator.creator_id)
      );
    });

  if (unchosenEligible.length > 0) {
    const candidate = unchosenEligible[0]!;
    const cid = candidate.creator.creator_id;
    const origVal = values.get(cid)!;

    let lo = 0;
    let hi = RISE_PERCENTAGES.length - 1;
    let bestPct: number | null = null;

    while (lo <= hi) {
      const mid = Math.floor((lo + hi) / 2);
      const pct = RISE_PERCENTAGES[mid]!;
      const factor = 1 + pct / 100;
      const boostedM = origVal.M * factor;
      const boostedL = origVal.L * factor;
      const boostedV = origVal.p.map((pIk) =>
        computePostValue(pIk, boostedM, boostedL, config.planner.lambda, origVal.trend_boost)
      );
      const modifiedValues = new Map(values);
      modifiedValues.set(cid, {
        ...origVal,
        M: boostedM,
        L: boostedL,
        v: boostedV,
      });

      let chosen = false;
      try {
        const res = await solveMainPlan({
          pool,
          values: modifiedValues,
          brief,
          config,
          caps: rulesRes.caps,
        });
        chosen = res.postsByCreator.has(cid);
      } catch {
        chosen = false;
      }

      if (chosen) {
        bestPct = pct;
        hi = mid - 1;
      } else {
        lo = mid + 1;
      }
    }

    if (bestPct !== null) {
      items.push(
        `${candidate.creator.name}'s expected performance rises by ${bestPct}%`
      );
    }
  }

  // 3. Budget +20%: report who would be added
  const higherBudget = Math.round(brief.budget_inr * 1.2);
  const higherBrief: Brief = {
    ...brief,
    budget_inr: higherBudget,
  };

  const { eligible: higherPool } = evaluateEligibility({
    creators: options.allCreators,
    snapshotPosts: options.snapshotPosts,
    brief: higherBrief,
    asOf: options.asOf,
    predictions: options.predictions,
    fits: options.fit,
    config,
  });

  if (higherPool.length >= higherBrief.limits.min_creators) {
    const higherValues = computeAllCreatorValues({
      pool: higherPool,
      snapshotPosts: options.snapshotPosts,
      asOf: options.asOf,
      maxPosts: K,
      forecasts: options.trends,
      topicMap: options.topics,
      config,
      overrideMWithUsual: options.overrideMWithUsual,
    });

    const higherConflicts = classifyConflicts({
      pool: higherPool,
      values: higherValues,
      snapshotPosts: options.snapshotPosts,
      forecasts: options.trends,
      topicMap: options.topics,
      audit: options.audit,
      config,
      hasInfluencerIntel: !options.overrideMWithUsual,
    });

    const higherCaps = new Map<string, number>();
    for (const item of higherPool) {
      const cid = item.creator.creator_id;
      if (rulesRes.caps.has(cid)) {
        higherCaps.set(cid, rulesRes.caps.get(cid)!);
      } else {
        let cap = K;
        if (options.audit !== null && !auditByCreator.has(cid)) cap = Math.min(cap, 1);
        if (higherConflicts.get(cid)?.cases.includes("very_low_trust")) cap = 0;
        higherCaps.set(cid, cap);
      }
    }

    try {
      const higherRes = await solveMainPlan({
        pool: higherPool,
        values: higherValues,
        brief: higherBrief,
        config,
        caps: higherCaps,
      });

      const higherNameById = new Map(
        higherPool.map((e) => [e.creator.creator_id, e.creator.name])
      );
      const addedNames = Array.from(higherRes.postsByCreator.keys())
        .filter((cid) => !selectedSet.has(cid))
        .map((cid) => higherNameById.get(cid) ?? cid)
        .sort();

      if (addedNames.length > 0) {
        items.push(
          `Budget increases by 20% to ${formatInr(higherBudget)}: would add ${addedNames.slice(0, 3).join(", ")}`
        );
      } else {
        const expandedNames = Array.from(higherRes.postsByCreator.entries())
          .filter(
            ([cid, posts]) => posts > (rulesRes.solved.postsByCreator.get(cid) ?? 0)
          )
          .map(([cid]) => higherNameById.get(cid) ?? cid)
          .sort();
        if (expandedNames.length > 0) {
          items.push(
            `Budget increases by 20% to ${formatInr(higherBudget)}: would buy more posts from ${expandedNames.slice(0, 3).join(", ")}`
          );
        }
      }
    } catch {
      // ignore if infeasible
    }
  }

  return items.slice(0, 3);
}

export async function buildExplanations(options: {
  allCreators: CreatorRecord[];
  pool: EligibleCreator[];
  whyOut: Map<string, string>;
  values: Map<string, CreatorValues>;
  rulesRes: RulesSolveResult;
  sim: SimulationResult;
  snapshotPosts: PostRecord[];
  brief: Brief;
  asOf: string;
  predictions: PredictionRow[];
  trends: ForecastRow[] | null;
  topics: TopicMapRow[] | null;
  audit: AuditRow[] | null;
  fit: FitRow[];
  config: AppConfig;
  overrideMWithUsual?: boolean | undefined;
}): Promise<ExplanationResult> {
  const postsByCreator = buildPostIndex(options.snapshotPosts);
  const { growthByTopic, topicsByPost } = buildTopicMaps(options.trends, options.topics);
  const auditByCreator = new Map((options.audit ?? []).map((a) => [a.creator_id, a]));
  const selectedIds = Array.from(options.rulesRes.solved.postsByCreator.keys()).sort();
  const selectedSet = new Set(selectedIds);

  // 13.1 Reasons & Evidence
  const { reasonsByCreator, evidenceByCreator } = buildReasonsAndEvidence({
    selectedIds,
    values: options.values,
    postsByCreator,
    auditByCreator,
    growthByTopic,
    topicsByPost,
    hasTrends: options.trends !== null && options.topics !== null,
    hasAudit: options.audit !== null,
    config: options.config,
  });

  // 13.3 Disagreement impacts
  const enrichedDisagreements = await enrichDisagreementsWithImpact({
    disagreements: options.rulesRes.disagreements,
    rulesRes: options.rulesRes,
    pool: options.pool,
    values: options.values,
    brief: options.brief,
    config: options.config,
    withCapSim: options.sim,
    auditByCreator,
  });

  // 13.2 Top 5 Rejected
  const rejected = buildRejectedList({
    allCreators: options.allCreators,
    selectedSet,
    values: options.values,
    whyOut: options.whyOut,
    caps: options.rulesRes.caps,
    disagreements: options.rulesRes.disagreements,
    auditByCreator,
    postsByCreator,
    asOf: options.asOf,
    brief: options.brief,
    config: options.config,
  });

  // 13.4 would_change_if
  const wouldChangeIf = await buildWouldChangeIf({
    allCreators: options.allCreators,
    pool: options.pool,
    values: options.values,
    rulesRes: options.rulesRes,
    snapshotPosts: options.snapshotPosts,
    brief: options.brief,
    asOf: options.asOf,
    predictions: options.predictions,
    trends: options.trends,
    topics: options.topics,
    audit: options.audit,
    fit: options.fit,
    config: options.config,
    overrideMWithUsual: options.overrideMWithUsual,
  });

  return {
    reasonsByCreator,
    evidenceByCreator,
    rejected,
    disagreements: enrichedDisagreements,
    wouldChangeIf,
  };
}