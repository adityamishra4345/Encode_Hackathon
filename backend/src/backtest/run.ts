import { execSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { loadConfig, type AppConfig } from "../core/config.js";
import { loadCsvDataset } from "../core/data.js";
import { evaluateEligibility } from "../core/eligibility.js";
import { runAgents } from "../core/agents.js";
import { buildPlan } from "../core/pipeline.js";
import type {
  Brief,
  CreatorRecord,
  PostRecord,
  SplitDates,
} from "../core/schemas.js";
import { addDays, computeSplits, snapshot } from "../core/snapshot.js";
import { PlanRepository } from "../db/repo.js";
import { LlmClient } from "../llm/groq.js";
import { generateFakeData } from "../stubs/fakeData.js";
import { alterPostsBeforeDate } from "./alter.js";
import {
  buildBaselinePredictions,
  computeBaselineRange,
  runMostFollowedBaseline,
} from "./baselines.js";
import { writeBacktestReport, type BacktestRow } from "./report.js";

export const DEFAULT_BACKTEST_BRIEF: Brief = {
  brand: "Sunscreen for daily use",
  goal: "Reach first-time buyers",
  audience: "Ages 18 to 30",
  topics: ["skincare", "beauty", "outdoor life"],
  avoid: ["medical claims"],
  budget_inr: 1000000,
  limits: {
    min_creators: 4,
    max_mega_creators: 2,
    max_posts_per_creator: 3,
    max_share_per_creator: 0.35,
  },
  exclude_creator_ids: [],
};

/**
 * Section 17.3:
 * Sum views of each bought creator's first n posts in [asOf, asOf + 28d).
 * Money spent on altered creators earns 0.
 */
export function scoreAllocation(options: {
  postsByCreator: Map<string, number>;
  cleanedPosts: PostRecord[];
  asOf: string;
  alteredCreatorIds?: Set<string> | undefined;
}): number {
  const windowEnd = addDays(options.asOf, 28);
  let totalScore = 0;

  for (const [cid, nPosts] of options.postsByCreator.entries()) {
    if (nPosts <= 0) continue;
    if (options.alteredCreatorIds?.has(cid)) continue;

    const futurePosts = options.cleanedPosts
      .filter(
        (p) =>
          p.creator_id === cid &&
          p.published_at >= options.asOf &&
          p.published_at < windowEnd &&
          Number.isFinite(p.views)
      )
      .sort(
        (a, b) =>
          a.published_at.localeCompare(b.published_at) ||
          a.post_id.localeCompare(b.post_id)
      )
      .slice(0, nPosts);

    for (const p of futurePosts) {
      totalScore += p.views;
    }
  }

  return totalScore;
}

export function getBacktestDates(splits: SplitDates, isFinal: boolean): string[] {
  const start = isFinal ? splits.test_start : splits.tune_start;
  return Array.from({ length: 5 }, (_, j) => addDays(start, 7 * j));
}

function getGitCommit(): string | null {
  try {
    return execSync("git rev-parse HEAD", { encoding: "utf8" }).trim();
  } catch {
    return null;
  }
}

export async function runBacktestSuite(options: {
  creators: CreatorRecord[];
  posts: PostRecord[];
  singleCollectionDate: boolean;
  splits: SplitDates;
  brief: Brief;
  config: AppConfig;
  useStubs: boolean;
  bridgeUrl: string;
  isFinal: boolean;
  repo?: PlanRepository | undefined;
  llm?: LlmClient | undefined;
}): Promise<BacktestRow[]> {
  const { creators, posts, singleCollectionDate, splits, brief, config } = options;
  const dates = getBacktestDates(splits, options.isFinal);
  const baselineRange = computeBaselineRange(posts, splits, singleCollectionDate);
  const rows: BacktestRow[] = [];

  for (const asOf of dates) {
    const snap = snapshot(posts, asOf, singleCollectionDate);

    // Run agents on unaltered snapshot
    const fullAgents = await runAgents({
      snapshotPosts: snap,
      brief,
      asOf,
      useStubs: options.useStubs,
      bridgeUrl: options.bridgeUrl,
      repo: options.repo,
    });

    if (!fullAgents.predictions) {
      throw new Error("Influencer Intel predictions missing during backtest.");
    }

    // Section 17.2: fixed eligibility pool on unaltered data shared by all runs
    const unalteredPool = evaluateEligibility({
      creators,
      snapshotPosts: snap,
      brief,
      asOf,
      predictions: fullAgents.predictions,
      fits: fullAgents.fit,
      config,
    });
    const eligibleIds = new Set(unalteredPool.eligible.map((e) => e.creator.creator_id));
    const fixedCreators = creators.filter((c) => eligibleIds.has(c.creator_id));
    const fixedFits = Array.from(eligibleIds).map((cid) => ({
      creator_id: cid,
      fits: true,
      reason: "Eligible on unaltered data",
    }));

    const baselinePreds = buildBaselinePredictions(fixedCreators, snap, baselineRange);

    const recordPlanRun = async (
      runName: string,
      planPromise: Promise<Awaited<ReturnType<typeof buildPlan>>>,
      alteredSet?: Set<string>
    ) => {
      const plan = await planPromise;
      const alloc = new Map(plan.creators.map((c) => [c.creator_id, c.posts]));
      const score = scoreAllocation({
        postsByCreator: alloc,
        cleanedPosts: posts,
        asOf,
        alteredCreatorIds: alteredSet,
      });
      const inRange =
        score >= plan.total_expected.low && score <= plan.total_expected.high;
      rows.push({
        date: asOf,
        run: runName,
        score,
        spend_inr: plan.spent_inr,
        expected_low: plan.total_expected.low,
        expected_mid: plan.total_expected.mid,
        expected_high: plan.total_expected.high,
        in_range: inRange,
        creators_count: plan.creators.length,
      });
    };

    // 1. full
    await recordPlanRun(
      "full",
      buildPlan({
        brief,
        asOf,
        predictions: fullAgents.predictions,
        trends: fullAgents.forecasts,
        topics: fullAgents.topicMap,
        audit: fullAgents.audit,
        fit: fixedFits,
        creators: fixedCreators,
        snapshotPosts: snap,
        config,
        llm: options.llm,
        skipExplanations: true,
      })
    );

    // 2. most_followed
    const mf = runMostFollowedBaseline({
      eligible: unalteredPool.eligible,
      brief,
      config,
    });
    const mfScore = scoreAllocation({
      postsByCreator: mf.postsByCreator,
      cleanedPosts: posts,
      asOf,
    });
    rows.push({
      date: asOf,
      run: "most_followed",
      score: mfScore,
      spend_inr: mf.spent_inr,
      expected_low: null,
      expected_mid: null,
      expected_high: null,
      in_range: null,
      creators_count: mf.postsByCreator.size,
    });

    // 3. planner_baseline (usual + baseline range, no Trend, no Auditor)
    await recordPlanRun(
      "planner_baseline",
      buildPlan({
        brief,
        asOf,
        predictions: baselinePreds,
        trends: null,
        topics: null,
        audit: null,
        fit: fixedFits,
        creators: fixedCreators,
        snapshotPosts: snap,
        config,
        llm: options.llm,
        overrideMWithUsual: true,
        skipExplanations: true,
      })
    );

    // 4. no_intel (usual + baseline range; Trend and Auditor on)
    await recordPlanRun(
      "no_intel",
      buildPlan({
        brief,
        asOf,
        predictions: baselinePreds,
        trends: fullAgents.forecasts,
        topics: fullAgents.topicMap,
        audit: fullAgents.audit,
        fit: fixedFits,
        creators: fixedCreators,
        snapshotPosts: snap,
        config,
        llm: options.llm,
        overrideMWithUsual: true,
        skipExplanations: true,
      })
    );

    // 5. no_trend (Trend off)
    await recordPlanRun(
      "no_trend",
      buildPlan({
        brief,
        asOf,
        predictions: fullAgents.predictions,
        trends: null,
        topics: null,
        audit: fullAgents.audit,
        fit: fixedFits,
        creators: fixedCreators,
        snapshotPosts: snap,
        config,
        llm: options.llm,
        skipExplanations: true,
      })
    );

    // 6. no_auditor (trust off, fit kept)
    await recordPlanRun(
      "no_auditor",
      buildPlan({
        brief,
        asOf,
        predictions: fullAgents.predictions,
        trends: fullAgents.forecasts,
        topics: fullAgents.topicMap,
        audit: null,
        fit: fixedFits,
        creators: fixedCreators,
        snapshotPosts: snap,
        config,
        llm: options.llm,
        skipExplanations: true,
      })
    );

    // 7 & 8. altered_full and altered_no_auditor
    const altered = alterPostsBeforeDate({
      posts,
      eligibleCreatorIds: Array.from(eligibleIds),
      asOf,
      topicMap: fullAgents.topicMap,
      seed: 42,
    });
    const alteredSnap = snapshot(altered.posts, asOf, singleCollectionDate);
    const alteredAgents = await runAgents({
      snapshotPosts: alteredSnap,
      brief,
      asOf,
      useStubs: options.useStubs,
      bridgeUrl: options.bridgeUrl,
      repo: options.repo,
    });
    const alteredSet = new Set(altered.alteredCreators.keys());

    if (alteredAgents.predictions) {
      await recordPlanRun(
        "altered_full",
        buildPlan({
          brief,
          asOf,
          predictions: alteredAgents.predictions,
          trends: alteredAgents.forecasts,
          topics: alteredAgents.topicMap,
          audit: alteredAgents.audit,
          fit: fixedFits,
          creators: fixedCreators,
          snapshotPosts: alteredSnap,
          config,
          llm: options.llm,
          skipExplanations: true,
        }),
        alteredSet
      );

      await recordPlanRun(
        "altered_no_auditor",
        buildPlan({
          brief,
          asOf,
          predictions: alteredAgents.predictions,
          trends: alteredAgents.forecasts,
          topics: alteredAgents.topicMap,
          audit: null,
          fit: fixedFits,
          creators: fixedCreators,
          snapshotPosts: alteredSnap,
          config,
          llm: options.llm,
          skipExplanations: true,
        }),
        alteredSet
      );
    }
  }

  return rows;
}

async function main() {
  const isFinal = process.argv.includes("--final");
  const isReplay =
    process.argv.includes("--replay") ||
    (process.env.LLM_MODE ?? "").toLowerCase() === "replay";

  const config = loadConfig();
  if (isReplay) {
    config.llm.mode = "replay";
  } else if (process.env.LLM_MODE === "off" || process.env.LLM_MODE === "live") {
    config.llm.mode = process.env.LLM_MODE;
  }

  const useStubs = (process.env.USE_STUBS ?? "true").toLowerCase() === "true";
  const bridgeUrl = process.env.BRIDGE_URL ?? "http://127.0.0.1:8001";
  const reportDir = path.resolve(process.cwd(), process.env.REPORT_DIR ?? "../report");
  const splitsPath = path.resolve(process.cwd(), process.env.ML_SPLITS_PATH ?? "../ml/splits.json");
  const repo = new PlanRepository(process.env.DB_PATH ?? "./spend_it_right.db");
  const llm = new LlmClient({ config: config.llm, repo });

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

  const rows = await runBacktestSuite({
    creators,
    posts,
    singleCollectionDate,
    splits,
    brief: DEFAULT_BACKTEST_BRIEF,
    config,
    useStubs,
    bridgeUrl,
    isFinal,
    repo,
    llm,
  });

  const { csvPath, mdPath } = writeBacktestReport(
    rows,
    {
      split: isFinal ? "final" : "tuning",
      gitCommit: isFinal ? getGitCommit() : null,
      generatedAt: new Date().toISOString(),
      useStubs,
    },
    reportDir
  );

  repo.close();
  console.log(
    `Backtest (${isFinal ? "final" : "tuning"}, llm=${config.llm.mode}) complete:\n- ${csvPath}\n- ${mdPath}`
  );
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  main().catch((err) => {
    console.error("Backtest failed:", err);
    process.exit(1);
  });
}