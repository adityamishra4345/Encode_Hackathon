import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { loadConfig } from "../src/core/config.js";
import type { EligibleCreator } from "../src/core/eligibility.js";
import type { Brief, PostRecord } from "../src/core/schemas.js";
import { computeSplits } from "../src/core/snapshot.js";
import { generateFakeData } from "../src/stubs/fakeData.js";
import {
  computeBaselineRange,
  runMostFollowedBaseline,
} from "../src/backtest/baselines.js";
import { alterPostsBeforeDate } from "../src/backtest/alter.js";
import {
  DEFAULT_BACKTEST_BRIEF,
  runBacktestSuite,
  scoreAllocation,
} from "../src/backtest/run.js";
import { writeBacktestReport } from "../src/backtest/report.js";

function makeEligible(
  id: string,
  followers: number,
  price: number
): EligibleCreator {
  return {
    creator: { creator_id: id, name: id, followers },
    price_per_post_inr: price,
    is_mega: followers >= 1_000_000,
    prediction: {
      creator_id: id,
      usual_result: 10000,
      log_low: -0.2,
      log_mid: 0,
      log_high: 0.2,
      history_posts: 20,
    },
    recent_posts_count: 4,
  };
}

describe("Phase 3: Baselines, Alter & Backtest", () => {
  const config = loadConfig(path.resolve(process.cwd(), "config.yaml"));

  it("matches a hand-worked most_followed baseline case across passes and limits", () => {
    // Budget 1,000,000; share cap 35% = 350,000; max_mega = 2; max_posts = 3
    // Order by followers desc, id asc: m1 (300k), m2 (300k), m3 (300k), b1 (120k), s1 (40k)
    // Pass 1:
    //  - m1: +300k (total 300k, mega 1)
    //  - m2: +300k (total 600k, mega 2)
    //  - m3: skipped (mega limit reached)
    //  - b1: +120k (total 720k)
    //  - s1: +40k  (total 760k)
    // Pass 2:
    //  - m1: skipped (600k > 350k share cap)
    //  - m2: skipped (600k > 350k share cap)
    //  - m3: skipped (has 0 posts, not pass-1=1)
    //  - b1: +120k (total 880k, b1 spend 240k <= 350k)
    //  - s1: +40k  (total 920k, s1 spend 80k <= 350k)
    // Pass 3:
    //  - b1: skipped (880k + 120k = 1000k, but b1 spend 360k > 350k share cap)
    //  - s1: +40k  (total 960k, s1 spend 120k <= 350k)
    const eligible: EligibleCreator[] = [
      makeEligible("s1", 80_000, 40_000),
      makeEligible("m2", 1_500_000, 300_000),
      makeEligible("m1", 2_000_000, 300_000),
      makeEligible("b1", 500_000, 120_000),
      makeEligible("m3", 1_200_000, 300_000),
    ];

    const brief: Brief = { ...DEFAULT_BACKTEST_BRIEF, budget_inr: 1_000_000 };
    const res = runMostFollowedBaseline({ eligible, brief, config });

    expect(res.postsByCreator.get("m1")).toBe(1);
    expect(res.postsByCreator.get("m2")).toBe(1);
    expect(res.postsByCreator.get("m3")).toBeUndefined();
    expect(res.postsByCreator.get("b1")).toBe(2);
    expect(res.postsByCreator.get("s1")).toBe(3);
    expect(res.spent_inr).toBe(960_000);
    expect(res.mega_count).toBe(2);
  });

  it("alters 20% of eligible creators evenly across 3 types without touching posts >= as_of", () => {
    const fake = generateFakeData({ numCreators: 60, postsPerCreator: 40 });
    const asOf = "2026-10-01";
    const eligibleIds = fake.creators.slice(0, 30).map((c) => c.creator_id);

    const res = alterPostsBeforeDate({
      posts: fake.posts,
      eligibleCreatorIds: eligibleIds,
      asOf,
      seed: 42,
    });

    // 20% of 30 = 6 altered creators (2 spike, 2 gap, 2 topic_swap)
    expect(res.alteredCreators.size).toBe(6);
    const counts = { spike: 0, gap: 0, topic_swap: 0 };
    for (const type of res.alteredCreators.values()) counts[type]++;
    expect(counts).toEqual({ spike: 2, gap: 2, topic_swap: 2 });

    // Every post on or after as_of must be byte-for-byte identical
    const origFuture = fake.posts.filter((p) => p.published_at >= asOf);
    const altFuture = res.posts.filter((p) => p.published_at >= asOf);
    expect(altFuture).toEqual(origFuture);
  });

  it("scores first n posts in [as_of, as_of+28d) and awards 0 to altered creators", () => {
    const posts: PostRecord[] = [
      { post_id: "p1", creator_id: "c1", published_at: "2026-09-30", title: "Before", views: 9999, collected_at: "2026-12-01" },
      { post_id: "p2", creator_id: "c1", published_at: "2026-10-01", title: "Day 0", views: 1000, collected_at: "2026-12-01" },
      { post_id: "p3", creator_id: "c1", published_at: "2026-10-10", title: "Day 9", views: 2000, collected_at: "2026-12-01" },
      { post_id: "p4", creator_id: "c1", published_at: "2026-10-20", title: "Day 19", views: 3000, collected_at: "2026-12-01" },
      { post_id: "p5", creator_id: "c2", published_at: "2026-10-05", title: "Altered", views: 50000, collected_at: "2026-12-01" },
    ];

    const alloc = new Map([
      ["c1", 2],
      ["c2", 1],
    ]);

    const scoreUnaltered = scoreAllocation({
      postsByCreator: alloc,
      cleanedPosts: posts,
      asOf: "2026-10-01",
    });
    expect(scoreUnaltered).toBe(1000 + 2000 + 50000);

    const scoreWithAltered = scoreAllocation({
      postsByCreator: alloc,
      cleanedPosts: posts,
      asOf: "2026-10-01",
      alteredCreatorIds: new Set(["c2"]),
    });
    expect(scoreWithAltered).toBe(1000 + 2000);
  });

  it("runs the full 5-date backtest suite and writes results.csv and results.md", async () => {
    const fake = generateFakeData({ numCreators: 60, postsPerCreator: 50 });
    const splits = computeSplits({
      posts: fake.posts,
      creators: fake.creators,
      singleCollectionDate: true,
      collectionDate: fake.collectionDate,
    });

    const baselineRange = computeBaselineRange(fake.posts, splits, true);
    expect(baselineRange.sample_size).toBeGreaterThan(0);
    expect(baselineRange.log_low).toBeLessThanOrEqual(0);
    expect(baselineRange.log_high).toBeGreaterThanOrEqual(0);

    // Use smaller simulation draws for fast unit test execution
    const fastConfig = {
      ...config,
      simulation: { ...config.simulation, draws: 500 },
    };

    const rows = await runBacktestSuite({
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      splits,
      brief: DEFAULT_BACKTEST_BRIEF,
      config: fastConfig,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
      isFinal: false,
    });

    // 5 dates x 8 runs = 40 rows
    expect(rows).toHaveLength(40);
    const tmpReportDir = fs.mkdtempSync(path.join(os.tmpdir(), "sir-report-"));
    const { csvPath, mdPath } = writeBacktestReport(
      rows,
      {
        split: "tuning",
        gitCommit: null,
        generatedAt: new Date().toISOString(),
        useStubs: true,
      },
      tmpReportDir
    );

    expect(fs.existsSync(csvPath)).toBe(true);
    expect(fs.existsSync(mdPath)).toBe(true);
    expect(fs.readFileSync(mdPath, "utf8")).toContain("## Summary by Run");
  }, 30_000);
});