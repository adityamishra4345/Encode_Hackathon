import type { AppConfig } from "../core/config.js";
import { evaluateEligibility, type EligibleCreator } from "../core/eligibility.js";
import type {
  AuditRow,
  Brief,
  CreatorRecord,
  FitRow,
  ForecastRow,
  PostRecord,
  PredictionRow,
  TopicMapRow,
} from "../core/schemas.js";
import { formatInr } from "../llm/guard.js";
import { classifyConflicts } from "./rules.js";
import { getHighs } from "./solver.js";
import { computeAllCreatorValues, type CreatorValues } from "./values.js";

export type RelaxationType =
  | "budget"
  | "min_creators"
  | "max_mega_creators"
  | "max_share_per_creator"
  | "combined";

export interface RelaxationSuggestion {
  type: RelaxationType;
  description: string;
  relaxedBrief: Brief;
}

export interface InfeasibilityAnalysis {
  message: string;
  suggestions: RelaxationSuggestion[];
}

function fmtCoef(n: number, decimals = 6): string {
  return Number.isFinite(n) ? n.toFixed(decimals) : (0).toFixed(decimals);
}

function buildLinearExpr(
  terms: Array<{ coef: number; varName: string }>,
  decimals = 6
): string {
  if (terms.length === 0) return "0";
  const parts: string[] = [];
  for (let i = 0; i < terms.length; i++) {
    const { coef, varName } = terms[i]!;
    const absVal = fmtCoef(Math.abs(coef), decimals);
    if (i === 0) {
      parts.push(coef < 0 ? `- ${absVal} ${varName}` : `${absVal} ${varName}`);
    } else {
      parts.push(coef < 0 ? `- ${absVal} ${varName}` : `+ ${absVal} ${varName}`);
    }
  }
  return parts.join(" ");
}

function cloneBrief(brief: Brief): Brief {
  return {
    ...brief,
    topics: [...brief.topics],
    avoid: [...brief.avoid],
    limits: { ...brief.limits },
    exclude_creator_ids: [...brief.exclude_creator_ids],
  };
}

interface SlackSolveInput {
  pool: EligibleCreator[];
  caps: Map<string, number>;
  brief: Brief;
  mode: RelaxationType;
}

interface SlackSolveOutput {
  feasible: boolean;
  s_budget: number;
  s_min_creators: number;
  s_mega: number;
  s_share: number;
}

async function solveSlackMilp(input: SlackSolveInput): Promise<SlackSolveOutput> {
  const { brief, mode } = input;
  const K = brief.limits.max_posts_per_creator;
  const B = brief.budget_inr;
  const N = brief.limits.min_creators;
  const Mm = brief.limits.max_mega_creators;
  const share = brief.limits.max_share_per_creator;
  const maxShareSlack = Math.max(0, 1 - share);
  const maxMinCreatorsSlack = Math.max(0, N - 1);

  const sortedPool = [...input.pool].sort((a, b) =>
    a.creator.creator_id.localeCompare(b.creator.creator_id)
  );

  if (sortedPool.length === 0) {
    return { feasible: false, s_budget: 0, s_min_creators: 0, s_mega: 0, s_share: 0 };
  }

  const binaryVars: string[] = [];
  const generalVars: string[] = [];
  const bounds: string[] = [];
  const constraints: string[] = [];

  const budgetTerms: Array<{ coef: number; varName: string }> = [];
  const minCreatorTerms: Array<{ coef: number; varName: string }> = [];
  const megaTerms: Array<{ coef: number; varName: string }> = [];

  for (let i = 0; i < sortedPool.length; i++) {
    const item = sortedPool[i]!;
    const cid = item.creator.creator_id;
    const price = item.price_per_post_inr;
    const cap = Math.min(K, Math.max(0, input.caps.get(cid) ?? K));

    const shareTerms: Array<{ coef: number; varName: string }> = [];
    const capTerms: Array<{ coef: number; varName: string }> = [];

    for (let k = 1; k <= K; k++) {
      const varName = `x${i}_${k}`;
      binaryVars.push(varName);
      budgetTerms.push({ coef: price, varName });
      shareTerms.push({ coef: price, varName });
      capTerms.push({ coef: 1, varName });

      if (k === 1) {
        minCreatorTerms.push({ coef: 1, varName });
        if (item.is_mega) {
          megaTerms.push({ coef: 1, varName });
        }
      } else {
        constraints.push(` mono_${i}_${k}: ${varName} - x${i}_${k - 1} <= 0`);
      }
    }

    // Share constraint per creator
    if (mode === "budget") {
      shareTerms.push({ coef: -share, varName: "s_b" });
    } else if (mode === "max_share_per_creator") {
      shareTerms.push({ coef: -B, varName: "s_sh" });
    } else if (mode === "combined") {
      // Conservative linear lower bound on (share + s_sh) * (B + s_b)
      shareTerms.push({ coef: -share, varName: "s_b" });
      shareTerms.push({ coef: -B, varName: "s_sh" });
    }
    constraints.push(` share_${i}: ${buildLinearExpr(shareTerms)} <= ${fmtCoef(share * B)}`);
    constraints.push(` cap_${i}: ${buildLinearExpr(capTerms)} <= ${cap}`);
  }

  // Budget constraint
  if (mode === "budget" || mode === "combined") {
    budgetTerms.push({ coef: -1, varName: "s_b" });
    bounds.push(" 0 <= s_b");
  }
  constraints.push(` budget: ${buildLinearExpr(budgetTerms)} <= ${B}`);

  // Min creators constraint (keep at least 1 creator selected when N >= 1)
  if (mode === "min_creators" || mode === "combined") {
    minCreatorTerms.push({ coef: 1, varName: "s_n" });
    generalVars.push("s_n");
    bounds.push(` 0 <= s_n <= ${maxMinCreatorsSlack}`);
  }
  constraints.push(` min_creators: ${buildLinearExpr(minCreatorTerms)} >= ${N}`);

  // Mega creators constraint
  if (megaTerms.length > 0) {
    if (mode === "max_mega_creators" || mode === "combined") {
      megaTerms.push({ coef: -1, varName: "s_m" });
      generalVars.push("s_m");
      bounds.push(" 0 <= s_m");
    }
    constraints.push(` max_mega: ${buildLinearExpr(megaTerms)} <= ${Mm}`);
  } else if (mode === "max_mega_creators" || mode === "combined") {
    generalVars.push("s_m");
    bounds.push(" 0 <= s_m <= 0");
  }

  // Share slack bounds
  if (mode === "max_share_per_creator" || mode === "combined") {
    bounds.push(` 0 <= s_sh <= ${fmtCoef(maxShareSlack)}`);
  }

  // Objective
  const objTerms: Array<{ coef: number; varName: string }> = [];
  if (mode === "budget") {
    objTerms.push({ coef: 1, varName: "s_b" });
  } else if (mode === "min_creators") {
    objTerms.push({ coef: 1, varName: "s_n" });
  } else if (mode === "max_mega_creators") {
    objTerms.push({ coef: 1, varName: "s_m" });
  } else if (mode === "max_share_per_creator") {
    objTerms.push({ coef: 1, varName: "s_sh" });
  } else {
    objTerms.push({ coef: 1 / Math.max(1, B), varName: "s_b" });
    objTerms.push({ coef: 1 / Math.max(1, N), varName: "s_n" });
    objTerms.push({ coef: 1 / Math.max(1, Mm), varName: "s_m" });
    objTerms.push({ coef: 1 / Math.max(1e-6, share), varName: "s_sh" });
  }

  const lines = [
    "Minimize",
    ` obj: ${buildLinearExpr(objTerms, 9)}`,
    "Subject To",
    ...constraints,
  ];
  if (bounds.length > 0) {
    lines.push("Bounds", ...bounds);
  }
  if (generalVars.length > 0) {
    lines.push("General", ` ${generalVars.join(" ")}`);
  }
  if (binaryVars.length > 0) {
    lines.push("Binary", ` ${binaryVars.join(" ")}`);
  }
  lines.push("End");

  const highs = await getHighs();
  const sol = highs.solve(lines.join("\n"), {
    time_limit: 10,
    output_flag: false,
  });

  const hasCols = sol.Columns !== undefined && Object.keys(sol.Columns).length > 0;
  const ok = sol.Status === "Optimal" || (sol.Status === "Time limit reached" && hasCols);
  if (!ok) {
    return { feasible: false, s_budget: 0, s_min_creators: 0, s_mega: 0, s_share: 0 };
  }

  const colVal = (name: string): number => {
    const col = sol.Columns?.[name];
    return col && "Primal" in col ? Math.max(0, Number(col.Primal)) : 0;
  };

  return {
    feasible: true,
    s_budget: colVal("s_b"),
    s_min_creators: Math.round(colVal("s_n")),
    s_mega: Math.round(colVal("s_m")),
    s_share: colVal("s_sh"),
  };
}

/**
 * Section 14: When no plan fits, solve single relaxations (budget, min_creators,
 * max_mega_creators, max_share_per_creator) on a pool without the price filter,
 * keeping fit, exclusions, and caps fixed. If none work alone, solve combined.
 */
export async function analyzeInfeasibility(options: {
  creators: CreatorRecord[];
  snapshotPosts: PostRecord[];
  brief: Brief;
  asOf: string;
  predictions: PredictionRow[];
  trends: ForecastRow[] | null;
  topics: TopicMapRow[] | null;
  audit: AuditRow[] | null;
  fit: FitRow[];
  config: AppConfig;
  existingCaps?: Map<string, number> | undefined;
  overrideMWithUsual?: boolean | undefined;
}): Promise<InfeasibilityAnalysis> {
  const { brief, config } = options;
  const K = brief.limits.max_posts_per_creator;

  // Pool without the price filter (fit, activity, exclusions, predictions still enforced)
  const { eligible: fullPool } = evaluateEligibility({
    creators: options.creators,
    snapshotPosts: options.snapshotPosts,
    brief,
    asOf: options.asOf,
    predictions: options.predictions,
    fits: options.fit,
    config,
    skipPriceFilter: true,
  });

  if (fullPool.length === 0) {
    return {
      message:
        "No valid plan fits because there are 0 eligible creators matching the brief, activity window, and exclusions.",
      suggestions: [],
    };
  }

  const values: Map<string, CreatorValues> = computeAllCreatorValues({
    pool: fullPool,
    snapshotPosts: options.snapshotPosts,
    asOf: options.asOf,
    maxPosts: K,
    forecasts: options.trends,
    topicMap: options.topics,
    config,
    overrideMWithUsual: options.overrideMWithUsual,
  });

  const conflicts = classifyConflicts({
    pool: fullPool,
    values,
    snapshotPosts: options.snapshotPosts,
    forecasts: options.trends,
    topicMap: options.topics,
    audit: options.audit,
    config,
    hasInfluencerIntel: !options.overrideMWithUsual,
  });

  const auditIds = new Set((options.audit ?? []).map((a) => a.creator_id));
  const caps = new Map<string, number>();

  for (const item of fullPool) {
    const cid = item.creator.creator_id;
    if (options.existingCaps?.has(cid)) {
      caps.set(cid, options.existingCaps.get(cid)!);
      continue;
    }
    let cap = K;
    if (options.audit !== null && !auditIds.has(cid)) {
      cap = Math.min(cap, 1);
    }
    if (conflicts.get(cid)?.cases.includes("very_low_trust")) {
      cap = 0;
    }
    caps.set(cid, cap);
  }

  const usableCreatorsCount = fullPool.filter(
    (e) => (caps.get(e.creator.creator_id) ?? K) >= 1
  ).length;

  if (usableCreatorsCount === 0) {
    return {
      message:
        "No valid plan fits because 0 eligible creators pass the fixed trust and eligibility rules.",
      suggestions: [],
    };
  }

  const suggestions: RelaxationSuggestion[] = [];

  // 1. Budget relaxation
  const budgetSol = await solveSlackMilp({
    pool: fullPool,
    caps,
    brief,
    mode: "budget",
  });
  if (budgetSol.feasible && budgetSol.s_budget > 0) {
    const addRupees = Math.ceil(budgetSol.s_budget);
    const newBudget = brief.budget_inr + addRupees;
    const relaxed = cloneBrief(brief);
    relaxed.budget_inr = newBudget;
    suggestions.push({
      type: "budget",
      description: `Raise budget by ${formatInr(addRupees)} to ${formatInr(newBudget)}`,
      relaxedBrief: relaxed,
    });
  }

  // 2. Min creators relaxation
  const minCSol = await solveSlackMilp({
    pool: fullPool,
    caps,
    brief,
    mode: "min_creators",
  });
  if (
    minCSol.feasible &&
    minCSol.s_min_creators > 0 &&
    brief.limits.min_creators - minCSol.s_min_creators >= 1
  ) {
    const newMin = brief.limits.min_creators - minCSol.s_min_creators;
    const relaxed = cloneBrief(brief);
    relaxed.limits.min_creators = newMin;
    suggestions.push({
      type: "min_creators",
      description: `Lower min_creators from ${brief.limits.min_creators} to ${newMin}`,
      relaxedBrief: relaxed,
    });
  }

  // 3. Mega limit relaxation
  const megaSol = await solveSlackMilp({
    pool: fullPool,
    caps,
    brief,
    mode: "max_mega_creators",
  });
  if (megaSol.feasible && megaSol.s_mega > 0) {
    const newMega = brief.limits.max_mega_creators + megaSol.s_mega;
    const relaxed = cloneBrief(brief);
    relaxed.limits.max_mega_creators = newMega;
    suggestions.push({
      type: "max_mega_creators",
      description: `Raise max_mega_creators from ${brief.limits.max_mega_creators} to ${newMega}`,
      relaxedBrief: relaxed,
    });
  }

  // 4. Share cap relaxation
  const shareSol = await solveSlackMilp({
    pool: fullPool,
    caps,
    brief,
    mode: "max_share_per_creator",
  });
  if (shareSol.feasible && shareSol.s_share > 0) {
    const newShare = Math.min(
      1,
      Math.ceil((brief.limits.max_share_per_creator + shareSol.s_share + 1e-9) * 10000) / 10000
    );
    const relaxed = cloneBrief(brief);
    relaxed.limits.max_share_per_creator = newShare;
    suggestions.push({
      type: "max_share_per_creator",
      description: `Raise max_share_per_creator from ${(brief.limits.max_share_per_creator * 100).toFixed(1)}% to ${(newShare * 100).toFixed(1)}%`,
      relaxedBrief: relaxed,
    });
  }

  // 5. Combined relaxation if no single relaxation works
  if (suggestions.length === 0) {
    const combSol = await solveSlackMilp({
      pool: fullPool,
      caps,
      brief,
      mode: "combined",
    });
    if (combSol.feasible) {
      const relaxed = cloneBrief(brief);
      const parts: string[] = [];

      if (combSol.s_budget > 0) {
        const addRupees = Math.ceil(combSol.s_budget);
        relaxed.budget_inr = brief.budget_inr + addRupees;
        parts.push(`budget to ${formatInr(relaxed.budget_inr)}`);
      }
      if (combSol.s_min_creators > 0) {
        relaxed.limits.min_creators = Math.max(
          1,
          brief.limits.min_creators - combSol.s_min_creators
        );
        parts.push(`min_creators to ${relaxed.limits.min_creators}`);
      }
      if (combSol.s_mega > 0) {
        relaxed.limits.max_mega_creators = brief.limits.max_mega_creators + combSol.s_mega;
        parts.push(`max_mega_creators to ${relaxed.limits.max_mega_creators}`);
      }
      if (combSol.s_share > 0) {
        const newShare = Math.min(
          1,
          Math.ceil((brief.limits.max_share_per_creator + combSol.s_share + 1e-9) * 10000) / 10000
        );
        relaxed.limits.max_share_per_creator = newShare;
        parts.push(`max_share_per_creator to ${(newShare * 100).toFixed(1)}%`);
      }

      if (parts.length > 0) {
        suggestions.push({
          type: "combined",
          description: `Combine changes: ${parts.join(", ")}`,
          relaxedBrief: relaxed,
        });
      }
    }
  }

  const scarcityNote =
    usableCreatorsCount < brief.limits.min_creators
      ? ` Only ${usableCreatorsCount} eligible creators pass the trust and eligibility checks, fewer than min_creators (${brief.limits.min_creators}).`
      : "";

  const message =
    suggestions.length > 0
      ? `No valid plan fits the current budget and limits.${scarcityNote} Options to make a plan feasible: ${suggestions.map((s) => s.description).join("; ")}.`
      : `No valid plan fits the current budget and limits.${scarcityNote}`;

  return { message, suggestions };
}