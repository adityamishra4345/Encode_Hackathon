import crypto from "node:crypto";
import type { AppConfig } from "./config.js";
import { evaluateEligibility } from "./eligibility.js";
import { runAgents, type AgentsOnFlags } from "./agents.js";
import {
  PlanSchema,
  type AuditRow,
  type Brief,
  type CreatorPlan,
  type CreatorRecord,
  type FitRow,
  type ForecastRow,
  type Plan,
  type PostRecord,
  type PredictionRow,
  type TopicMapRow,
} from "./schemas.js";
import { snapshot } from "./snapshot.js";
import { computeAllCreatorValues } from "../planner/values.js";
import { solveWithRules, type RulesSolveResult } from "../planner/rules.js";
import { simulatePlan } from "../planner/simulate.js";
import { InfeasiblePlanError } from "../planner/solver.js";
import { buildExplanations } from "../planner/explain.js";
import { analyzeInfeasibility } from "../planner/infeasible.js";
import type { LlmClient } from "../llm/groq.js";
import type { PlanRepository } from "../db/repo.js";

export function assertPlanLimits(plan: Plan, config: AppConfig): void {
  const { limits, budget_inr } = plan.brief;
  const maxShareSpend = limits.max_share_per_creator * budget_inr;

  if (plan.spent_inr > budget_inr) {
    throw new Error(`Limit violation: spent_inr (${plan.spent_inr}) > budget (${budget_inr})`);
  }
  if (plan.creators.length < limits.min_creators) {
    throw new Error(
      `Limit violation: creators (${plan.creators.length}) < min_creators (${limits.min_creators})`
    );
  }

  let megaCount = 0;
  let sumSpent = 0;
  for (const c of plan.creators) {
    if (c.posts > limits.max_posts_per_creator) {
      throw new Error(`Limit violation: ${c.creator_id} posts (${c.posts}) > max_posts`);
    }
    if (c.amount_inr > maxShareSpend + 1e-6) {
      throw new Error(`Limit violation: ${c.creator_id} amount (${c.amount_inr}) > share cap`);
    }
    if (c.followers >= config.mega_followers) megaCount++;
    sumSpent += c.amount_inr;

    if (!(c.expected.low <= c.expected.mid && c.expected.mid <= c.expected.high)) {
      throw new Error(`Invalid range ordering for ${c.creator_id}`);
    }
  }

  if (sumSpent !== plan.spent_inr) {
    throw new Error(`Spend mismatch: sum (${sumSpent}) !== spent_inr (${plan.spent_inr})`);
  }
  if (megaCount > limits.max_mega_creators) {
    throw new Error(`Limit violation: mega creators (${megaCount}) > ${limits.max_mega_creators}`);
  }
  if (
    !(
      plan.total_expected.low <= plan.total_expected.mid &&
      plan.total_expected.mid <= plan.total_expected.high
    )
  ) {
    throw new Error("Invalid total_expected range ordering");
  }
}

export async function buildPlan(params: {
  planId?: string | undefined;
  version?: number | undefined;
  llm?: LlmClient | undefined;
  hasInfluencerIntel?: boolean | undefined;
  brief: Brief;
  asOf: string;
  predictions: PredictionRow[];
  trends: ForecastRow[] | null;
  topics: TopicMapRow[] | null;
  audit: AuditRow[] | null;
  fit: FitRow[];
  creators: CreatorRecord[];
  snapshotPosts: PostRecord[];
  config: AppConfig;
  overrideMWithUsual?: boolean | undefined;
}): Promise<Plan> {
  const startMs = Date.now();
  const { brief, asOf, config } = params;

  const { eligible, why_out } = evaluateEligibility({
    creators: params.creators,
    snapshotPosts: params.snapshotPosts,
    brief,
    asOf,
    predictions: params.predictions,
    fits: params.fit,
    config,
  });

  const values = computeAllCreatorValues({
    pool: eligible,
    snapshotPosts: params.snapshotPosts,
    asOf,
    maxPosts: brief.limits.max_posts_per_creator,
    forecasts: params.trends,
    topicMap: params.topics,
    config,
    overrideMWithUsual: params.overrideMWithUsual,
  });

  const auditByCreator = new Map<string, AuditRow>();
  if (params.audit) {
    for (const a of params.audit) auditByCreator.set(a.creator_id, a);
  }

  let rulesRes: RulesSolveResult;
  try {
    rulesRes = await solveWithRules({
      pool: eligible,
      values,
      snapshotPosts: params.snapshotPosts,
      brief,
      forecasts: params.trends,
      topicMap: params.topics,
      audit: params.audit,
      config,
      llm: params.llm,
      hasInfluencerIntel: params.hasInfluencerIntel ?? !params.overrideMWithUsual,
      planId: params.planId,
    });
  } catch (err) {
    if (err instanceof InfeasiblePlanError) {
      const analysis = await analyzeInfeasibility({
        creators: params.creators,
        snapshotPosts: params.snapshotPosts,
        brief,
        asOf,
        predictions: params.predictions,
        trends: params.trends,
        topics: params.topics,
        audit: params.audit,
        fit: params.fit,
        config,
        overrideMWithUsual: params.overrideMWithUsual,
      });
      throw new InfeasiblePlanError(analysis.message);
    }
    throw err;
  }

  const solved = rulesRes.solved;

  const sim = simulatePlan({
    postsByCreator: solved.postsByCreator,
    values,
    config,
  });

  const explanations = await buildExplanations({
    allCreators: params.creators,
    pool: eligible,
    whyOut: why_out,
    values,
    rulesRes,
    sim,
    snapshotPosts: params.snapshotPosts,
    brief,
    asOf,
    predictions: params.predictions,
    trends: params.trends,
    topics: params.topics,
    audit: params.audit,
    fit: params.fit,
    config,
    overrideMWithUsual: params.overrideMWithUsual,
  });

  const eligibleById = new Map(eligible.map((e) => [e.creator.creator_id, e]));
  const selectedIds = Array.from(solved.postsByCreator.keys()).sort();

  let spentInr = 0;
  const creatorsOut: CreatorPlan[] = selectedIds.map((cid) => {
    const item = eligibleById.get(cid)!;
    const val = values.get(cid)!;
    const posts = solved.postsByCreator.get(cid)!;
    const amount = posts * item.price_per_post_inr;
    spentInr += amount;

    const auditRow = auditByCreator.get(cid);
    return {
      creator_id: cid,
      name: item.creator.name,
      followers: item.creator.followers,
      posts,
      price_per_post_inr: item.price_per_post_inr,
      amount_inr: amount,
      usual_result: val.usual_result,
      expected: sim.creatorExpected.get(cid) ?? { low: 0, mid: 0, high: 0 },
      trust: auditRow ? auditRow.trust : null,
      flags: auditRow ? auditRow.flags : [],
      reasons: explanations.reasonsByCreator.get(cid) ?? ["Good expected views for the price"],
      evidence: explanations.evidenceByCreator.get(cid) ?? [],
    };
  });

  const seconds = Number(((Date.now() - startMs) / 1000).toFixed(3));
  const planId = params.planId ?? `pln_${crypto.randomBytes(4).toString("hex")}`;

  const plan: Plan = PlanSchema.parse({
    plan_id: planId,
    version: params.version ?? 1,
    status: "draft",
    as_of: asOf,
    brief,
    spent_inr: spentInr,
    total_expected: sim.totalExpected,
    creators: creatorsOut,
    rejected: explanations.rejected,
    disagreements: explanations.disagreements,
    would_change_if: explanations.wouldChangeIf,
    meta: {
      llm_model: params.llm?.model ?? config.llm.model,
      llm_cost_inr: Number(rulesRes.llmCostInr.toFixed(6)),
      seconds,
    },
  });

  assertPlanLimits(plan, config);
  return plan;
}

export async function runPlan(options: {
  brief: Brief;
  asOf: string;
  creators: CreatorRecord[];
  posts: PostRecord[];
  singleCollectionDate: boolean;
  config: AppConfig;
  useStubs: boolean;
  bridgeUrl: string;
  repo?: PlanRepository | undefined;
  llm?: LlmClient | undefined;
  agentsOn?: Partial<AgentsOnFlags> | undefined;
  planId?: string | undefined;
  version?: number | undefined;
}): Promise<{ plan: Plan; dataHash: string }> {
  const snap = snapshot(options.posts, options.asOf, options.singleCollectionDate);

  const outputs = await runAgents({
    snapshotPosts: snap,
    brief: options.brief,
    asOf: options.asOf,
    useStubs: options.useStubs,
    bridgeUrl: options.bridgeUrl,
    repo: options.repo,
    agentsOn: options.agentsOn,
  });

  if (!outputs.predictions) {
    throw new Error(
      "Predictions are required for runPlan (use baseline helper in Phase 3 for no_intel)."
    );
  }

  const plan = await buildPlan({
    planId: options.planId,
    version: options.version,
    llm: options.llm,
    brief: options.brief,
    asOf: options.asOf,
    predictions: outputs.predictions,
    trends: outputs.forecasts,
    topics: outputs.topicMap,
    audit: outputs.audit,
    fit: outputs.fit,
    creators: options.creators,
    snapshotPosts: snap,
    config: options.config,
  });

  return { plan, dataHash: outputs.dataHash };
}