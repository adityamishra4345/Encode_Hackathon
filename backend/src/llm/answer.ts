import type { AppConfig } from "../core/config.js";
import { runAgents } from "../core/agents.js";
import { evaluateEligibility } from "../core/eligibility.js";
import { runPlan } from "../core/pipeline.js";
import {
  ReplySchema,
  type CreatorRecord,
  type Plan,
  type PostRecord,
  type Reply,
} from "../core/schemas.js";
import { snapshot } from "../core/snapshot.js";
import {
  NotFoundError,
  PlanRepository,
  VersionConflictError,
} from "../db/repo.js";
import { solveWithRules } from "../planner/rules.js";
import { simulatePlan } from "../planner/simulate.js";
import { InfeasiblePlanError, solveMainPlan } from "../planner/solver.js";
import { computeAllCreatorValues } from "../planner/values.js";
import {
  applyBriefAction,
  parseMessageAction,
  resolveCreatorName,
} from "./actions.js";
import type { LlmClient } from "./groq.js";
import { formatInr, formatViews, renderGuardedAnswer } from "./guard.js";

export interface MessageHandlerContext {
  config: AppConfig;
  configHash: string;
  repo: PlanRepository;
  llm?: LlmClient | undefined;
  creators: CreatorRecord[];
  posts: PostRecord[];
  singleCollectionDate: boolean;
  useStubs: boolean;
  bridgeUrl: string;
}

function buildPlanFacts(plan: Plan): Record<string, string> {
  const facts: Record<string, string> = {
    budget: formatInr(plan.brief.budget_inr),
    spent: formatInr(plan.spent_inr),
    remaining: formatInr(plan.brief.budget_inr - plan.spent_inr),
    total_low: formatViews(plan.total_expected.low),
    total_mid: formatViews(plan.total_expected.mid),
    total_high: formatViews(plan.total_expected.high),
    creator_count: String(plan.creators.length),
    disagreement_count: String(plan.disagreements.length),
    version: String(plan.version),
  };

  plan.creators.forEach((c, idx) => {
    const n = idx + 1;
    facts[`c${n}_name`] = c.name;
    facts[`c${n}_posts`] = String(c.posts);
    facts[`c${n}_amount`] = formatInr(c.amount_inr);
    facts[`c${n}_usual`] = formatViews(c.usual_result);
    facts[`c${n}_low`] = formatViews(c.expected.low);
    facts[`c${n}_mid`] = formatViews(c.expected.mid);
    facts[`c${n}_high`] = formatViews(c.expected.high);
  });

  return facts;
}

function explainFallbackTemplate(plan: Plan): string {
  const topLines = plan.creators
    .slice(0, 5)
    .map(
      (_, idx) =>
        `{c${idx + 1}_name} ({c${idx + 1}_posts} posts, {c${idx + 1}_amount}, expected {c${idx + 1}_low} to {c${idx + 1}_high} views)`
    )
    .join("; ");
  return (
    `This plan allocates {spent} out of {budget} across {creator_count} creators, ` +
    `with expected views between {total_low} and {total_high} (median {total_mid}). ` +
    `Selected creators include: ${topLines}.`
  );
}

async function handleWhyNot(options: {
  plan: Plan;
  creator: CreatorRecord;
  message: string;
  ctx: MessageHandlerContext;
}): Promise<string> {
  const { plan, creator, ctx } = options;
  const cid = creator.creator_id;

  // 1. Already in plan
  const existing = plan.creators.find((c) => c.creator_id === cid);
  if (existing) {
    const facts = {
      target_name: existing.name,
      target_posts: String(existing.posts),
      target_amount: formatInr(existing.amount_inr),
      target_low: formatViews(existing.expected.low),
      target_mid: formatViews(existing.expected.mid),
      target_high: formatViews(existing.expected.high),
    };
    const fallback =
      "{target_name} is already included in this plan with {target_posts} posts for {target_amount} (expected {target_low} to {target_high} views).";
    const rendered = await renderGuardedAnswer({
      question: options.message,
      facts,
      fallbackTemplate: fallback,
      llm: ctx.llm,
      planId: plan.plan_id,
    });
    return rendered.text;
  }

  // 2. Re-evaluate eligibility (using cached agent outputs) to check why_out
  const snap = snapshot(ctx.posts, plan.as_of, ctx.singleCollectionDate);
  const agents = await runAgents({
    snapshotPosts: snap,
    brief: plan.brief,
    asOf: plan.as_of,
    useStubs: ctx.useStubs,
    bridgeUrl: ctx.bridgeUrl,
    repo: ctx.repo,
  });

  if (!agents.predictions) {
    return `${creator.name} could not be evaluated because predictions are unavailable.`;
  }

  const { eligible, why_out } = evaluateEligibility({
    creators: ctx.creators,
    snapshotPosts: snap,
    brief: plan.brief,
    asOf: plan.as_of,
    predictions: agents.predictions,
    fits: agents.fit,
    config: ctx.config,
  });

  const outReason = why_out.get(cid);
  if (outReason) {
    const facts = { target_name: creator.name, out_reason: outReason };
    const fallback = "{target_name} was not eligible for this plan: {out_reason}.";
    const rendered = await renderGuardedAnswer({
      question: options.message,
      facts,
      fallbackTemplate: fallback,
      llm: ctx.llm,
      planId: plan.plan_id,
    });
    return rendered.text;
  }

  // 3. Check rule / disagreement decision
  const disagreement = plan.disagreements.find((d) => d.creator_id === cid);
  if (disagreement) {
    const facts = {
      target_name: creator.name,
      decision: disagreement.decision,
      reason: disagreement.why,
    };
    const fallback =
      "{target_name} was affected by a disagreement rule ({decision}): {reason}";
    const rendered = await renderGuardedAnswer({
      question: options.message,
      facts,
      fallbackTemplate: fallback,
      llm: ctx.llm,
      planId: plan.plan_id,
    });
    return rendered.text;
  }

  // 4. Eligible and uncapped (or capped > 0): force y_X = 1, solve, compare (do not save)
  const values = computeAllCreatorValues({
    pool: eligible,
    snapshotPosts: snap,
    asOf: plan.as_of,
    maxPosts: plan.brief.limits.max_posts_per_creator,
    forecasts: agents.forecasts,
    topicMap: agents.topicMap,
    config: ctx.config,
  });

  const rulesRes = await solveWithRules({
    pool: eligible,
    values,
    snapshotPosts: snap,
    brief: plan.brief,
    forecasts: agents.forecasts,
    topicMap: agents.topicMap,
    audit: agents.audit,
    config: ctx.config,
    llm: ctx.llm,
    planId: plan.plan_id,
  });

  const targetCap = rulesRes.caps.get(cid) ?? plan.brief.limits.max_posts_per_creator;
  if (targetCap === 0) {
    const facts = {
      target_name: creator.name,
      reason: "blocked by the trust or disagreement rules",
    };
    const fallback = "{target_name} was excluded because they were {reason}.";
    const rendered = await renderGuardedAnswer({
      question: options.message,
      facts,
      fallbackTemplate: fallback,
      llm: ctx.llm,
      planId: plan.plan_id,
    });
    return rendered.text;
  }

  try {
    const forced = await solveMainPlan({
      pool: eligible,
      values,
      brief: plan.brief,
      config: ctx.config,
      caps: rulesRes.caps,
      forceIncludeCreatorId: cid,
    });

    const currentPosts = new Map(plan.creators.map((c) => [c.creator_id, c.posts]));
    const currentSim = simulatePlan({ postsByCreator: currentPosts, values, config: ctx.config });
    const forcedSim = simulatePlan({
      postsByCreator: forced.postsByCreator,
      values,
      config: ctx.config,
    });

    const droppedNames = plan.creators
      .filter((c) => !forced.postsByCreator.has(c.creator_id))
      .map((c) => c.name);

    const deltaMid = forcedSim.totalExpected.mid - currentSim.totalExpected.mid;
    const direction = deltaMid < 0 ? "drop" : "increase";
    const facts: Record<string, string> = {
      target_name: creator.name,
      dropped_names: droppedNames.length > 0 ? droppedNames.join(", ") : "no creators",
      delta_views: formatViews(Math.abs(deltaMid)),
      direction,
      current_mid: formatViews(currentSim.totalExpected.mid),
      forced_mid: formatViews(forcedSim.totalExpected.mid),
    };

    const fallback =
      "Forcing {target_name} into the plan would drop {dropped_names} and {direction} median expected views by {delta_views} (from {current_mid} to {forced_mid}).";

    const rendered = await renderGuardedAnswer({
      question: options.message,
      facts,
      fallbackTemplate: fallback,
      llm: ctx.llm,
      planId: plan.plan_id,
    });
    return rendered.text;
  } catch (err) {
    if (err instanceof InfeasiblePlanError) {
      const facts = { target_name: creator.name };
      const fallback =
        "{target_name} could not be added without breaking the current budget or plan limits.";
      const rendered = await renderGuardedAnswer({
        question: options.message,
        facts,
        fallbackTemplate: fallback,
        llm: ctx.llm,
        planId: plan.plan_id,
      });
      return rendered.text;
    }
    throw err;
  }
}

export async function handlePlanMessage(options: {
  planId: string;
  message: string;
  version: number;
  ctx: MessageHandlerContext;
}): Promise<Reply> {
  const { planId, message, version, ctx } = options;

  // Section 15.3: load latest; if version differs -> 409
  const latest = ctx.repo.getLatestPlan(planId);
  if (!latest) {
    throw new NotFoundError(`Plan ${planId} not found.`);
  }
  if (latest.version !== version) {
    throw new VersionConflictError(
      `Version ${version} is outdated; latest version is ${latest.version}.`
    );
  }

  const { action } = await parseMessageAction({
    message,
    llm: ctx.llm,
    planId,
  });

  // 1. out_of_scope
  if (action.action === "out_of_scope") {
    return ReplySchema.parse({
      reply:
        "I can explain this spending plan, check why a creator was not selected, or update the budget, limits, brief, or excluded creators.",
      plan_changed: false,
      changes: [],
      plan: latest,
    });
  }

  // 2. explain
  if (action.action === "explain") {
    const facts = buildPlanFacts(latest);
    const rendered = await renderGuardedAnswer({
      question: message,
      facts,
      fallbackTemplate: explainFallbackTemplate(latest),
      llm: ctx.llm,
      planId,
    });
    return ReplySchema.parse({
      reply: rendered.text,
      plan_changed: false,
      changes: [],
      plan: latest,
    });
  }

  // 3. why_not
  if (action.action === "why_not") {
    const match = resolveCreatorName(action.creator_name ?? "", ctx.creators);
    if (match.status === "not_found") {
      return ReplySchema.parse({
        reply:
          "I could not find a matching creator in the dataset. Please specify the exact creator name or ID.",
        plan_changed: false,
        changes: [],
        plan: latest,
      });
    }
    if (match.status === "ambiguous") {
      const names = match.candidates.map((c) => c.name).join(", ");
      return ReplySchema.parse({
        reply: `Multiple creators matched that name (${names}). Please specify which one you mean.`,
        plan_changed: false,
        changes: [],
        plan: latest,
      });
    }

    const replyText = await handleWhyNot({
      plan: latest,
      creator: match.creator,
      message,
      ctx,
    });
    return ReplySchema.parse({
      reply: replyText,
      plan_changed: false,
      changes: [],
      plan: latest,
    });
  }

  // 4. change_* (change_budget, change_limit, exclude_creator, change_brief)
  let resolvedCreator: CreatorRecord | undefined;
  if (action.action === "exclude_creator") {
    const match = resolveCreatorName(action.creator_name ?? "", ctx.creators);
    if (match.status === "not_found") {
      return ReplySchema.parse({
        reply:
          "I could not find a matching creator to exclude. Please specify the exact creator name or ID.",
        plan_changed: false,
        changes: [],
        plan: latest,
      });
    }
    if (match.status === "ambiguous") {
      const names = match.candidates.map((c) => c.name).join(", ");
      return ReplySchema.parse({
        reply: `Multiple creators matched that name (${names}). Please clarify which one to exclude.`,
        plan_changed: false,
        changes: [],
        plan: latest,
      });
    }
    resolvedCreator = match.creator;
  }

  const mutation = applyBriefAction({
    brief: latest.brief,
    action,
    resolvedCreator,
  });

  if (!mutation.ok) {
    return ReplySchema.parse({
      reply: mutation.errorMessage,
      plan_changed: false,
      changes: [],
      plan: latest,
    });
  }

  // Re-run planner with same as_of, incremented version, status "draft"
  const { plan: updatedPlan, dataHash } = await runPlan({
    planId: latest.plan_id,
    version: latest.version + 1,
    brief: mutation.brief,
    asOf: latest.as_of,
    creators: ctx.creators,
    posts: ctx.posts,
    singleCollectionDate: ctx.singleCollectionDate,
    config: ctx.config,
    useStubs: ctx.useStubs,
    bridgeUrl: ctx.bridgeUrl,
    repo: ctx.repo,
    llm: ctx.llm,
  });

  ctx.repo.savePlanVersion({
    plan: updatedPlan,
    dataHash,
    configHash: ctx.configHash,
  });

  ctx.repo.saveLlmDecisions(
    updatedPlan.plan_id,
    updatedPlan.version,
    updatedPlan.disagreements.map((d) => ({
      creator_id: d.creator_id,
      decision: d.decision,
      why: d.why,
    }))
  );

  const facts: Record<string, string> = {
    ...buildPlanFacts(updatedPlan),
    change_summary: mutation.changes.join("; "),
  };

  const fallback =
    "Updated the plan ({change_summary}). The new draft allocates {spent} out of {budget} across {creator_count} creators with expected views from {total_low} to {total_high} (median {total_mid}).";

  const rendered = await renderGuardedAnswer({
    question: message,
    facts,
    fallbackTemplate: fallback,
    llm: ctx.llm,
    planId: updatedPlan.plan_id,
  });

  return ReplySchema.parse({
    reply: rendered.text,
    plan_changed: true,
    changes: mutation.changes,
    plan: updatedPlan,
  });
}