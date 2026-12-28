import { createRequire } from "node:module";
import type { Highs } from "highs";
import type { AppConfig } from "../core/config.js";
import type { EligibleCreator } from "../core/eligibility.js";
import type { Brief } from "../core/schemas.js";
import type { CreatorValues } from "./values.js";

const require = createRequire(import.meta.url);
const loadHighs = require("highs") as () => Promise<Highs>;

export class InfeasiblePlanError extends Error {
  constructor(message = "No valid spending plan satisfies the given budget and limits.") {
    super(message);
    this.name = "InfeasiblePlanError";
  }
}

let highsInstancePromise: Promise<Highs> | null = null;

export function getHighs(): Promise<Highs> {
  if (!highsInstancePromise) {
    highsInstancePromise = loadHighs();
  }
  return highsInstancePromise;
}

export interface ExtraCut {
  creatorIds: string[];
  maxSelected: number;
}

export interface SolveResult {
  postsByCreator: Map<string, number>;
  objectiveValue: number;
  status: string;
}

function fmtCoef(n: number): string {
  // Fixed precision avoids scientific-notation edge cases in CPLEX LP text
  return Number.isFinite(n) ? n.toFixed(6) : "0.000000";
}

function buildLinearExpr(terms: Array<{ coef: number; varName: string }>): string {
  if (terms.length === 0) return "0";
  const parts: string[] = [];
  for (let i = 0; i < terms.length; i++) {
    const { coef, varName } = terms[i]!;
    const absVal = fmtCoef(Math.abs(coef));
    if (i === 0) {
      parts.push(coef < 0 ? `- ${absVal} ${varName}` : `${absVal} ${varName}`);
    } else {
      parts.push(coef < 0 ? `- ${absVal} ${varName}` : `+ ${absVal} ${varName}`);
    }
  }
  return parts.join(" ");
}

export async function solveMainPlan(options: {
  pool: EligibleCreator[];
  values: Map<string, CreatorValues>;
  brief: Brief;
  config: AppConfig;
  caps?: Map<string, number> | undefined;
  extraCuts?: ExtraCut[] | undefined;
  forceIncludeCreatorId?: string | undefined;
}): Promise<SolveResult> {
  const { brief, config } = options;
  const K = brief.limits.max_posts_per_creator;
  const budget = brief.budget_inr;
  const maxShareSpend = brief.limits.max_share_per_creator * budget;
  const epsilon = config.planner.epsilon;

  // Deterministic sort by creator_id before building model
  const sortedPool = [...options.pool].sort((a, b) =>
    a.creator.creator_id.localeCompare(b.creator.creator_id)
  );

  if (sortedPool.length < brief.limits.min_creators) {
    throw new InfeasiblePlanError(
      `Only ${sortedPool.length} eligible creators available, fewer than min_creators (${brief.limits.min_creators}).`
    );
  }

  const objTerms: Array<{ coef: number; varName: string }> = [];
  const budgetTerms: Array<{ coef: number; varName: string }> = [];
  const minCreatorTerms: Array<{ coef: number; varName: string }> = [];
  const megaTerms: Array<{ coef: number; varName: string }> = [];
  const constraints: string[] = [];
  const binaryVars: string[] = [];
  const idxByCreator = new Map<string, number>();

  for (let i = 0; i < sortedPool.length; i++) {
    const item = sortedPool[i]!;
    const cid = item.creator.creator_id;
    idxByCreator.set(cid, i);

    const val = options.values.get(cid);
    if (!val) throw new Error(`Missing computed values for creator ${cid}`);

    const price = item.price_per_post_inr;
    const cap = Math.min(K, Math.max(0, options.caps?.get(cid) ?? K));
    const shareTerms: Array<{ coef: number; varName: string }> = [];
    const capTerms: Array<{ coef: number; varName: string }> = [];

    for (let k = 1; k <= K; k++) {
      const varName = `x${i}_${k}`;
      binaryVars.push(varName);

      const vIk = val.v[k - 1] ?? 0;
      const objCoef = vIk - epsilon * price;
      objTerms.push({ coef: objCoef, varName });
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

    constraints.push(` share_${i}: ${buildLinearExpr(shareTerms)} <= ${fmtCoef(maxShareSpend)}`);
    constraints.push(` cap_${i}: ${buildLinearExpr(capTerms)} <= ${cap}`);
  }

  constraints.push(` budget: ${buildLinearExpr(budgetTerms)} <= ${budget}`);
  constraints.push(` min_creators: ${buildLinearExpr(minCreatorTerms)} >= ${brief.limits.min_creators}`);

  if (megaTerms.length > 0) {
    constraints.push(` max_mega: ${buildLinearExpr(megaTerms)} <= ${brief.limits.max_mega_creators}`);
  }

  if (options.forceIncludeCreatorId) {
    const forcedIdx = idxByCreator.get(options.forceIncludeCreatorId);
    if (forcedIdx !== undefined) {
      constraints.push(` force_inc: x${forcedIdx}_1 >= 1`);
    }
  }

  if (options.extraCuts) {
    options.extraCuts.forEach((cut, cutIdx) => {
      const cutTerms: Array<{ coef: number; varName: string }> = [];
      for (const cid of cut.creatorIds) {
        const idx = idxByCreator.get(cid);
        if (idx !== undefined) {
          cutTerms.push({ coef: 1, varName: `x${idx}_1` });
        }
      }
      if (cutTerms.length > 0) {
        constraints.push(` cut_${cutIdx}: ${buildLinearExpr(cutTerms)} <= ${cut.maxSelected}`);
      }
    });
  }

  const lpText = [
    "Maximize",
    ` obj: ${buildLinearExpr(objTerms)}`,
    "Subject To",
    ...constraints,
    "Binary",
    ` ${binaryVars.join(" ")}`,
    "End",
  ].join("\n");

  const highs = await getHighs();
  const sol = highs.solve(lpText, {
    time_limit: 10,
    output_flag: false,
  });

  if (sol.Status === "Infeasible") {
    throw new InfeasiblePlanError();
  }

  const hasFeasibleColumns =
    sol.Columns !== undefined && Object.keys(sol.Columns).length > 0;

  if (sol.Status !== "Optimal" && !(sol.Status === "Time limit reached" && hasFeasibleColumns)) {
    throw new Error(`HiGHS solver failed with status: ${sol.Status}`);
  }

  const postsByCreator = new Map<string, number>();
  for (let i = 0; i < sortedPool.length; i++) {
    const cid = sortedPool[i]!.creator.creator_id;
    let bought = 0;
    for (let k = 1; k <= K; k++) {
      const col = sol.Columns?.[`x${i}_${k}`];
      const primal = col && "Primal" in col ? Number(col.Primal) : 0;
      if (primal >= 0.5) bought++;
    }
    if (bought > 0) {
      postsByCreator.set(cid, bought);
    }
  }

  return {
    postsByCreator,
    objectiveValue: Number(sol.ObjectiveValue ?? 0),
    status: sol.Status,
  };
}