import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { runAgents } from "../src/core/agents.js";
import { loadConfig } from "../src/core/config.js";
import { evaluateEligibility } from "../src/core/eligibility.js";
import { choosePortfolio } from "../src/core/pipeline.js";
import type { Brief } from "../src/core/schemas.js";
import { computeSplits, snapshot } from "../src/core/snapshot.js";
import { PlanRepository } from "../src/db/repo.js";
import { LlmClient } from "../src/llm/groq.js";
import { computeAllCreatorValues } from "../src/planner/values.js";
import { writeBacktestReport } from "../src/backtest/report.js";
import { runBacktestSuite } from "../src/backtest/run.js";
import { runTuning } from "../src/backtest/tune.js";
import { generateFakeData } from "../src/stubs/fakeData.js";

const config = loadConfig(path.resolve(process.cwd(), "config.yaml"));

const BRIEF: Brief = {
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

describe("Phase 7: portfolio choice, tuning, and replay-mode reproducibility", () => {
  const tempDirs: string[] = [];
  let repo: PlanRepository | null = null;

  afterEach(() => {
    repo?.close();
    repo = null;
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop()!;
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it("generates up to k distinct portfolio candidates and picks the largest J", async () => {
    const fake = generateFakeData({ numCreators: 50, postsPerCreator: 40 });
    const asOf = "2026-10-15";
    const snap = snapshot(fake.posts, asOf, true);

    const agents = await runAgents({
      snapshotPosts: snap,
      brief: BRIEF,
      asOf,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
    });

    const { eligible } = evaluateEligibility({
      creators: fake.creators,
      snapshotPosts: snap,
      brief: BRIEF,
      asOf,
      predictions: agents.predictions!,
      fits: agents.fit,
      config,
    });

    const values = computeAllCreatorValues({
      pool: eligible,
      snapshotPosts: snap,
      asOf,
      maxPosts: BRIEF.limits.max_posts_per_creator,
      forecasts: agents.forecasts,
      topicMap: agents.topicMap,
      config,
    });

    const k5Config = {
      ...config,
      portfolio: { k: 5, alpha: 0.5 },
    };

    const result = await choosePortfolio({
      pool: eligible,
      values,
      snapshotPosts: snap,
      brief: BRIEF,
      forecasts: agents.forecasts,
      topicMap: agents.topicMap,
      audit: agents.audit,
      config: k5Config,
      hasInfluencerIntel: true,
    });

    expect(result.candidates.length).toBeGreaterThan(1);
    expect(result.candidates.length).toBeLessThanOrEqual(5);

    const bestJ = Math.max(...result.candidates.map((c) => c.scoreJ));
    expect(result.chosen.scoreJ).toBeCloseTo(bestJ, 6);

    // Every candidate satisfies the diversity cut against previous candidates
    for (let i = 1; i < result.candidates.length; i++) {
      const prevSet = new Set(result.candidates[i - 1]!.rulesRes.solved.postsByCreator.keys());
      const currSet = new Set(result.candidates[i]!.rulesRes.solved.postsByCreator.keys());
      let overlap = 0;
      for (const cid of currSet) {
        if (prevSet.has(cid)) overlap++;
      }
      expect(overlap).toBeLessThanOrEqual(prevSet.size - 2);
    }
  });

  it("tunes (lambda, beta, H, alpha) excluding unseen creators, computes Brier scores, and writes loadable tuned.yaml", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "sir-tune-"));
    tempDirs.push(tmpDir);
    const tunedPath = path.join(tmpDir, "tuned.yaml");

    const fake = generateFakeData({ numCreators: 60, postsPerCreator: 60 });
    const splits = computeSplits({
      posts: fake.posts,
      creators: fake.creators,
      singleCollectionDate: true,
      collectionDate: fake.collectionDate,
    });

    repo = new PlanRepository(":memory:");
    const res = await runTuning({
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      splits,
      brief: BRIEF,
      config,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
      repo,
      tunedOutputPath: tunedPath,
      // Compact grid for fast unit test execution
      lambdaGrid: [0.2, 0.5],
      betaGrid: [0, 0.5],
      hGrid: [4, 8],
      alphaGrid: [0.25, 0.75],
    });

    expect(fs.existsSync(tunedPath)).toBe(true);
    expect(res.grid_results.length).toBe(8);
    expect(res.alpha_results.length).toBe(2);
    expect(res.brier.observations).toBeGreaterThan(0);
    expect(res.brier.overall).toBeGreaterThanOrEqual(0);
    expect(res.brier.overall).toBeLessThanOrEqual(1);

    // Verify loadConfig reads tuned.yaml overrides cleanly
    const reloaded = loadConfig(path.resolve(process.cwd(), "config.yaml"), tunedPath);
    expect(reloaded.planner.lambda).toBe(res.tuned.lambda);
    expect(reloaded.planner.beta).toBe(res.tuned.beta);
    expect(reloaded.portfolio.alpha).toBe(res.tuned.alpha);
    expect(reloaded.publish.half_life_weeks).toBe(res.tuned.half_life_weeks);
  });

  it("acceptance: runs backtest cleanly in replay mode with zero live LLM calls and writes report files", async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "sir-replay-"));
    tempDirs.push(tmpDir);

    const fake = generateFakeData({ numCreators: 60, postsPerCreator: 60 });
    const splits = computeSplits({
      posts: fake.posts,
      creators: fake.creators,
      singleCollectionDate: true,
      collectionDate: fake.collectionDate,
    });

    repo = new PlanRepository(":memory:");
    let liveCalls = 0;
    const replayLlm = new LlmClient({
      config: { ...config.llm, mode: "replay" },
      repo,
      transport: async () => {
        liveCalls++;
        throw new Error("Replay mode must never make live LLM calls");
      },
    });

    const rows = await runBacktestSuite({
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      splits,
      brief: BRIEF,
      config: { ...config, llm: { ...config.llm, mode: "replay" } },
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
      isFinal: false,
      repo,
      llm: replayLlm,
    });

    expect(liveCalls).toBe(0);
    expect(rows.length).toBeGreaterThan(0);

    const { csvPath, mdPath } = writeBacktestReport(
      rows,
      {
        split: "tuning",
        gitCommit: null,
        generatedAt: new Date().toISOString(),
        useStubs: true,
      },
      tmpDir
    );

    expect(fs.existsSync(csvPath)).toBe(true);
    expect(fs.existsSync(mdPath)).toBe(true);
  });
});