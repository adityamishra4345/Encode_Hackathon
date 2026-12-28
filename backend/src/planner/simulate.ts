import type { AppConfig } from "../core/config.js";
import { createNormalRng, createSeededRng } from "../core/random.js";
import type { Range } from "../core/schemas.js";
import { evalYFromZ, viewsFromLog, type CreatorValues } from "./values.js";

export interface SimulationResult {
  creatorExpected: Map<string, Range>;
  totalExpected: Range;
  totalMean: number;
  totalP10: number;
}

function percentileSorted(sorted: Float64Array, p: number): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const idx = p * (n - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(n - 1, Math.ceil(idx));
  const frac = idx - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
}

function summarizeDraws(draws: Float64Array): {
  range: Range;
  mean: number;
  p10: number;
} {
  let sum = 0;
  for (let i = 0; i < draws.length; i++) {
    sum += draws[i]!;
  }
  const sorted = new Float64Array(draws);
  sorted.sort();

  const p10 = percentileSorted(sorted, 0.1);
  const p50 = percentileSorted(sorted, 0.5);
  const p90 = percentileSorted(sorted, 0.9);

  return {
    range: {
      low: Math.round(p10),
      mid: Math.round(p50),
      high: Math.round(p90),
    },
    mean: sum / Math.max(1, draws.length),
    p10,
  };
}

export function simulatePlan(options: {
  postsByCreator: Map<string, number>;
  values: Map<string, CreatorValues>;
  config: AppConfig;
}): SimulationResult {
  const D = options.config.simulation.draws;
  const rho = options.config.simulation.rho;
  const seed = options.config.planner.seed;
  const sqrtRho = Math.sqrt(rho);
  const sqrtOneMinusRho = Math.sqrt(1 - rho);

  const planTotals = new Float64Array(D);
  const creatorExpected = new Map<string, Range>();

  const selectedIds = Array.from(options.postsByCreator.keys()).sort();

  for (const cid of selectedIds) {
    const postsBought = options.postsByCreator.get(cid) ?? 0;
    if (postsBought <= 0) continue;

    const val = options.values.get(cid);
    if (!val) throw new Error(`Missing values for simulated creator ${cid}`);

    const rng = createSeededRng(seed, cid);
    const nextNormal = createNormalRng(rng);
    const creatorTotals = new Float64Array(D);

    for (let d = 0; d < D; d++) {
      const a = nextNormal();
      const u = rng();
      let cTotal = 0;

      for (let k = 0; k < postsBought; k++) {
        const e = nextNormal();
        const pIk = val.p[k] ?? 0;
        if (u < pIk) {
          const z = Math.max(-3, Math.min(3, sqrtRho * a + sqrtOneMinusRho * e));
          const y = evalYFromZ(z, val.log_mid, val.sL, val.sR);
          cTotal += viewsFromLog(val.usual_result, y);
        }
      }

      creatorTotals[d] = cTotal;
      planTotals[d] = planTotals[d]! + cTotal;
    }

    creatorExpected.set(cid, summarizeDraws(creatorTotals).range);
  }

  const totalStats = summarizeDraws(planTotals);

  return {
    creatorExpected,
    totalExpected: totalStats.range,
    totalMean: totalStats.mean,
    totalP10: totalStats.p10,
  };
}