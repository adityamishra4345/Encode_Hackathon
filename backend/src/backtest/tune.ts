import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import YAML from "yaml";
import { runAgents, type AgentOutputs } from "../core/agents.js";
import { loadConfig, type AppConfig } from "../core/config.js";
import { loadCsvDataset } from "../core/data.js";
import { evaluateEligibility } from "../core/eligibility.js";
import { buildPlan } from "../core/pipeline.js";
import type { Brief, CreatorRecord, PostRecord, SplitDates } from "../core/schemas.js";
import { addDays, computeSplits, snapshot } from "../core/snapshot.js";
import { PlanRepository } from "../db/repo.js";
import type { LlmClient } from "../llm/groq.js";
import { computePublicationChances } from "../planner/values.js";
import { generateFakeData } from "../stubs/fakeData.js";
import { DEFAULT_BACKTEST_BRIEF, getBacktestDates, scoreAllocation } from "./run.js";

export const DEFAULT_LAMBDA_GRID = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];
export const DEFAULT_BETA_GRID = [0, 0.25, 0.5, 1];
export const DEFAULT_H_GRID = [4, 8];
export const DEFAULT_ALPHA_GRID = [0, 0.25, 0.5, 0.75, 1];

export interface GridTrialResult {
  lambda: number;
  beta: number;
  half_life_weeks: number;
  total_score: number;
}

export interface AlphaTrialResult {
  alpha: number;
  total_score: number;
}

export interface BrierScores {
  p1: number;
  p2: number;
  p3: number;
  overall: number;
  observations: number;
}

export interface TuningResult {
  tuned: {
    lambda: number;
    beta: number;
    alpha: number;
    half_life_weeks: number;
  };
  best_k1_score: number;
  best_k5_score: number;
  use_k5: boolean;
  brier: BrierScores;
  grid_results: GridTrialResult[];
  alpha_results: AlphaTrialResult[];
}

interface PreparedTuningDate {
  asOf: string;
  snap: PostRecord[];
  agents: AgentOutputs;
  eligibleCreators: CreatorRecord[];
  fixedFits: Array<{ creator_id: string; fits: boolean; reason: string }>;
}

/**
 * Section 17.6: Brier score of p_i1..p_i3 over seen eligible creators across tuning dates.
 */
export function computePublishBrierScores(options: {
  preparedDates: PreparedTuningDate[];
  allPosts: PostRecord[];
  config: AppConfig;
}): BrierScores {
  const sqErr = [0, 0, 0];
  let count = 0;

  for (const pd of options.preparedDates) {
    const windowEnd = addDays(pd.asOf, 28);

    const snapByCreator = new Map<string, PostRecord[]>();
    for (const p of pd.snap) {
      const list = snapByCreator.get(p.creator_id) ?? [];
      list.push(p);
      snapByCreator.set(p.creator_id, list);
    }

    const futureCountByCreator = new Map<string, number>();
    for (const p of options.allPosts) {
      if (p.published_at >= pd.asOf && p.published_at < windowEnd) {
        futureCountByCreator.set(
          p.creator_id,
          (futureCountByCreator.get(p.creator_id) ?? 0) + 1
        );
      }
    }

    for (const c of pd.eligibleCreators) {
      const cPosts = snapByCreator.get(c.creator_id) ?? [];
      const probs = computePublicationChances(cPosts, pd.asOf, 3, options.config);
      const actualCount = futureCountByCreator.get(c.creator_id) ?? 0;

      for (let k = 0; k < 3; k++) {
        const y = actualCount >= k + 1 ? 1 : 0;
        const diff = (probs[k] ?? 0) - y;
        sqErr[k] = sqErr[k]! + diff * diff;
      }
      count++;
    }
  }

  if (count === 0) {
    return { p1: 0, p2: 0, p3: 0, overall: 0, observations: 0 };
  }

  const p1 = sqErr[0]! / count;
  const p2 = sqErr[1]! / count;
  const p3 = sqErr[2]! / count;
  return {
    p1: Number(p1.toFixed(6)),
    p2: Number(p2.toFixed(6)),
    p3: Number(p3.toFixed(6)),
    overall: Number(((p1 + p2 + p3) / 3).toFixed(6)),
    observations: count,
  };
}

function cloneConfigWithOverrides(
  base: AppConfig,
  overrides: {
    lambda: number;
    beta: number;
    half_life_weeks: number;
    k: number;
    alpha: number;
  }
): AppConfig {
  return {
    ...base,
    publish: { ...base.publish, half_life_weeks: overrides.half_life_weeks },
    planner: { ...base.planner, lambda: overrides.lambda, beta: overrides.beta },
    portfolio: { ...base.portfolio, k: overrides.k, alpha: overrides.alpha },
  };
}

export async function runTuning(options: {
  creators: CreatorRecord[];
  posts: PostRecord[];
  singleCollectionDate: boolean;
  splits: SplitDates;
  brief: Brief;
  config: AppConfig;
  useStubs: boolean;
  bridgeUrl: string;
  repo?: PlanRepository | undefined;
  llm?: LlmClient | undefined;
  tunedOutputPath?: string | undefined;
  lambdaGrid?: number[] | undefined;
  betaGrid?: number[] | undefined;
  hGrid?: number[] | undefined;
  alphaGrid?: number[] | undefined;
}): Promise<TuningResult> {
  const { splits, brief, config } = options;

  // Section 17.6: Exclude unseen creators from tuning
  const unseenSet = new Set(splits.unseen_creator_ids);
  const seenCreators = options.creators.filter((c) => !unseenSet.has(c.creator_id));
  const seenPosts = options.posts.filter((p) => !unseenSet.has(p.creator_id));
  const tuningDates = getBacktestDates(splits, false);

  // Precompute snapshots and agent outputs once per tuning date
  const preparedDates: PreparedTuningDate[] = [];
  for (const asOf of tuningDates) {
    const snap = snapshot(seenPosts, asOf, options.singleCollectionDate);
    const agents = await runAgents({
      snapshotPosts: snap,
      brief,
      asOf,
      useStubs: options.useStubs,
      bridgeUrl: options.bridgeUrl,
      repo: options.repo,
    });
    if (!agents.predictions) {
      throw new Error(`Missing predictions during tuning for date ${asOf}`);
    }
    const pool = evaluateEligibility({
      creators: seenCreators,
      snapshotPosts: snap,
      brief,
      asOf,
      predictions: agents.predictions,
      fits: agents.fit,
      config,
    });
    const eligibleIds = new Set(pool.eligible.map((e) => e.creator.creator_id));
    const eligibleCreators = seenCreators.filter((c) => eligibleIds.has(c.creator_id));
    const fixedFits = Array.from(eligibleIds).map((cid) => ({
      creator_id: cid,
      fits: true,
      reason: "Eligible on tuning data",
    }));

    preparedDates.push({ asOf, snap, agents, eligibleCreators, fixedFits });
  }

  const evaluateConfig = async (trialConfig: AppConfig): Promise<number> => {
    let totalScore = 0;
    for (const pd of preparedDates) {
      const plan = await buildPlan({
        brief,
        asOf: pd.asOf,
        predictions: pd.agents.predictions!,
        trends: pd.agents.forecasts,
        topics: pd.agents.topicMap,
        audit: pd.agents.audit,
        fit: pd.fixedFits,
        creators: pd.eligibleCreators,
        snapshotPosts: pd.snap,
        config: trialConfig,
        llm: options.llm,
        skipExplanations: true,
      });
      const alloc = new Map(plan.creators.map((c) => [c.creator_id, c.posts]));
      totalScore += scoreAllocation({
        postsByCreator: alloc,
        cleanedPosts: seenPosts,
        asOf: pd.asOf,
      });
    }
    return totalScore;
  };

  const lambdas = options.lambdaGrid ?? DEFAULT_LAMBDA_GRID;
  const betas = options.betaGrid ?? DEFAULT_BETA_GRID;
  const hs = options.hGrid ?? DEFAULT_H_GRID;
  const alphas = options.alphaGrid ?? DEFAULT_ALPHA_GRID;

  // 1. Grid search over (lambda, beta, H) with k = 1
  const gridResults: GridTrialResult[] = [];
  for (const h of hs) {
    for (const beta of betas) {
      for (const lambda of lambdas) {
        const trialCfg = cloneConfigWithOverrides(config, {
          lambda,
          beta,
          half_life_weeks: h,
          k: 1,
          alpha: config.portfolio.alpha,
        });
        const totalScore = await evaluateConfig(trialCfg);
        gridResults.push({
          lambda,
          beta,
          half_life_weeks: h,
          total_score: totalScore,
        });
      }
    }
  }

  // Section 17.6: Maximise total actual score; among results within 2% of best, take larger lambda
  const maxGridScore = Math.max(...gridResults.map((r) => r.total_score));
  const threshold = maxGridScore * 0.98;
  const withinTwoPct = gridResults.filter((r) => r.total_score >= threshold);

  withinTwoPct.sort(
    (a, b) =>
      b.lambda - a.lambda ||
      b.total_score - a.total_score ||
      a.beta - b.beta ||
      b.half_life_weeks - a.half_life_weeks
  );
  const chosenGrid = withinTwoPct[0]!;

  // 2. Tune alpha with k = 5 at the chosen (lambda, beta, H)
  const alphaResults: AlphaTrialResult[] = [];
  for (const alpha of alphas) {
    const trialCfg = cloneConfigWithOverrides(config, {
      lambda: chosenGrid.lambda,
      beta: chosenGrid.beta,
      half_life_weeks: chosenGrid.half_life_weeks,
      k: 5,
      alpha,
    });
    const totalScore = await evaluateConfig(trialCfg);
    alphaResults.push({ alpha, total_score: totalScore });
  }

  alphaResults.sort((a, b) => b.total_score - a.total_score || b.alpha - a.alpha);
  const bestAlphaTrial = alphaResults[0]!;
  const useK5 = bestAlphaTrial.total_score > chosenGrid.total_score;

  // 3. Brier score of p_i1..p_i3 at chosen H
  const brierCfg = cloneConfigWithOverrides(config, {
    lambda: chosenGrid.lambda,
    beta: chosenGrid.beta,
    half_life_weeks: chosenGrid.half_life_weeks,
    k: 1,
    alpha: bestAlphaTrial.alpha,
  });
  const brier = computePublishBrierScores({
    preparedDates,
    allPosts: seenPosts,
    config: brierCfg,
  });

  const tuned = {
    lambda: chosenGrid.lambda,
    beta: chosenGrid.beta,
    alpha: useK5 ? bestAlphaTrial.alpha : config.portfolio.alpha,
    half_life_weeks: chosenGrid.half_life_weeks,
  };

  if (options.tunedOutputPath) {
    fs.mkdirSync(path.dirname(options.tunedOutputPath), { recursive: true });
    fs.writeFileSync(options.tunedOutputPath, YAML.stringify(tuned), "utf8");
  }

  return {
    tuned,
    best_k1_score: chosenGrid.total_score,
    best_k5_score: bestAlphaTrial.total_score,
    use_k5: useK5,
    brier,
    grid_results: gridResults,
    alpha_results: alphaResults,
  };
}

async function main() {
  const config = loadConfig();
  const useStubs = (process.env.USE_STUBS ?? "true").toLowerCase() === "true";
  const bridgeUrl = process.env.BRIDGE_URL ?? "http://127.0.0.1:8001";
  const reportDir = path.resolve(process.cwd(), process.env.REPORT_DIR ?? "../report");
  const splitsPath = path.resolve(process.cwd(), process.env.ML_SPLITS_PATH ?? "../ml/splits.json");
  const tunedPath = path.resolve(process.cwd(), "tuned.yaml");
  const repo = new PlanRepository(process.env.DB_PATH ?? "./spend_it_right.db");

  let creators: CreatorRecord[];
  let posts: PostRecord[];
  let singleCollectionDate: boolean;
  let collectionDate: string;

  if (useStubs) {
    const fake = generateFakeData();
    creators = fake.creators;
    posts = fake.posts;
    singleCollectionDate = true;
    collectionDate = fake.collectionDate;
  } else {
    const dataDir = path.resolve(process.cwd(), process.env.DATA_DIR ?? "../data/processed");
    const loaded = loadCsvDataset({
      creatorsCsvPath: path.join(dataDir, "creators.csv"),
      postsCsvPath: path.join(dataDir, "posts.csv"),
      timezone: config.timezone,
      collectionDateConfig: config.collection_date,
      dropsOutputPath: path.join(reportDir, "data_drops.json"),
    });
    creators = loaded.creators;
    posts = loaded.posts;
    singleCollectionDate = loaded.singleCollectionDate;
    collectionDate = loaded.collectionDate;
  }

  const splits = computeSplits({
    posts,
    creators,
    singleCollectionDate,
    collectionDate,
    splitsJsonPath: splitsPath,
  });

  const result = await runTuning({
    creators,
    posts,
    singleCollectionDate,
    splits,
    brief: DEFAULT_BACKTEST_BRIEF,
    config,
    useStubs,
    bridgeUrl,
    repo,
    tunedOutputPath: tunedPath,
  });

  repo.close();
  console.log("Tuning complete. Wrote:", tunedPath);
  console.log("Tuned params:", result.tuned);
  console.log(
    `k=1 score: ${result.best_k1_score}, k=5 score: ${result.best_k5_score} (use_k5=${result.use_k5})`
  );
  console.log("Publication Brier scores:", result.brier);
}

const isMain =
  process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error("Tuning failed:", err);
    process.exit(1);
  });
}