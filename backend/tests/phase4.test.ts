import path from "node:path";
import { describe, expect, it } from "vitest";
import { loadConfig } from "../src/core/config.js";
import { buildPlan } from "../src/core/pipeline.js";
import type {
  AuditRow,
  Brief,
  CreatorRecord,
  FitRow,
  ForecastRow,
  PostRecord,
  PredictionRow,
  TopicMapRow,
} from "../src/core/schemas.js";
import { addDays } from "../src/core/snapshot.js";
import { PlanRepository } from "../src/db/repo.js";
import { LlmClient } from "../src/llm/groq.js";

const BRIEF: Brief = {
  brand: "Sunscreen",
  goal: "Reach",
  audience: "18-30",
  topics: ["skincare"],
  avoid: [],
  budget_inr: 400_000,
  limits: {
    min_creators: 4,
    max_mega_creators: 2,
    max_posts_per_creator: 3,
    max_share_per_creator: 0.35,
  },
  exclude_creator_ids: [],
};

function makeSyntheticScenario() {
  const asOf = "2026-10-01";
  const creators: CreatorRecord[] = [];
  const posts: PostRecord[] = [];
  const predictions: PredictionRow[] = [];
  const fits: FitRow[] = [];
  const audits: AuditRow[] = [];
  const topicMap: TopicMapRow[] = [];

  for (let i = 1; i <= 8; i++) {
    const cid = `c${i}`;
    creators.push({ creator_id: cid, name: `Creator ${i}`, followers: 60_000 }); // ₹40k/post
    fits.push({ creator_id: cid, fits: true, reason: "Fits" });

    // 15 recent posts so p_ik is high and eligible
    for (let p = 0; p < 15; p++) {
      const pid = `${cid}_p${p}`;
      posts.push({
        post_id: pid,
        creator_id: cid,
        published_at: addDays(asOf, -(p * 5 + 8)),
        title: `Skincare video ${p}`,
        views: i === 1 ? 500_000 : i === 2 ? 400_000 : 100_000,
        collected_at: "2026-11-01",
      });
      topicMap.push({ post_id: pid, topic_id: "t_hot" });
    }
    // 3 posts in last 28 days for eligibility
    for (let r = 1; r <= 3; r++) {
      const pid = `${cid}_r${r}`;
      posts.push({
        post_id: pid,
        creator_id: cid,
        published_at: addDays(asOf, -r),
        title: `Recent skincare ${r}`,
        views: Number.NaN,
        collected_at: "2026-11-01",
      });
      topicMap.push({ post_id: pid, topic_id: "t_hot" });
    }

    predictions.push({
      creator_id: cid,
      usual_result: i === 1 ? 500_000 : i === 2 ? 400_000 : 100_000,
      log_low: -0.2,
      log_mid: 0.15,
      log_high: 0.4,
      history_posts: 18,
    });

    // c1: very_low_trust (0.2) -> fixed cap 0
    // c2: medium_trust (0.55) -> borderline (LLM decides 0 or 1)
    // c3..c8: high trust (0.9)
    audits.push({
      creator_id: cid,
      trust: i === 1 ? 0.2 : i === 2 ? 0.55 : 0.9,
      flags: i === 1 ? ["view_spike"] : i === 2 ? ["posting_gap"] : [],
      evidence: [],
    });
  }

  const forecasts: ForecastRow[] = [{ topic_id: "t_hot", label: "Skincare", growth: 1.5 }];
  return { asOf, creators, posts, predictions, fits, audits, forecasts, topicMap };
}

describe("Phase 4: Disagreement Rules & Borderline Review Loop", () => {
  const baseConfig = loadConfig(path.resolve(process.cwd(), "config.yaml"));
  const fastConfig = {
    ...baseConfig,
    simulation: { ...baseConfig.simulation, draws: 500 },
  };

  it("rejects very_low_trust creator (cap 0) and runs LLM review for borderline creator with caching", async () => {
    const s = makeSyntheticScenario();
    const repo = new PlanRepository(":memory:");
    let callCount = 0;

    const llm = new LlmClient({
      config: { ...fastConfig.llm, mode: "live" },
      repo,
      transport: async () => {
        callCount++;
        return {
          content: JSON.stringify({
            cap: 1,
            why: "Moderate audit risk warrants limiting exposure to a single post.",
          }),
          tokens_in: 120,
          tokens_out: 30,
        };
      },
    });

    const plan = await buildPlan({
      brief: BRIEF,
      asOf: s.asOf,
      predictions: s.predictions,
      trends: s.forecasts,
      topics: s.topicMap,
      audit: s.audits,
      fit: s.fits,
      creators: s.creators,
      snapshotPosts: s.posts,
      config: fastConfig,
      llm,
    });

    // c1 (trust 0.2) must NOT be selected, and must be recorded in disagreements
    expect(plan.creators.find((c) => c.creator_id === "c1")).toBeUndefined();
    const d1 = plan.disagreements.find((d) => d.creator_id === "c1");
    expect(d1?.decision).toBe("rejected");

    // c2 (trust 0.55) was reviewed and capped at 1 post
    const c2 = plan.creators.find((c) => c.creator_id === "c2");
    expect(c2?.posts).toBe(1);
    const d2 = plan.disagreements.find((d) => d.creator_id === "c2");
    expect(d2?.decision).toBe("one_post");
    expect(/\d/.test(d2?.why ?? "")).toBe(false);
    expect(callCount).toBe(1);
    expect(plan.meta.llm_cost_inr).toBeGreaterThan(0);

    // Second run with same repo hits llm_cache (no additional transport calls)
    await buildPlan({
      brief: BRIEF,
      asOf: s.asOf,
      predictions: s.predictions,
      trends: s.forecasts,
      topics: s.topicMap,
      audit: s.audits,
      fit: s.fits,
      creators: s.creators,
      snapshotPosts: s.posts,
      config: fastConfig,
      llm,
    });
    expect(callCount).toBe(1);
    repo.close();
  });

  it("falls back to cap 1 when the LLM fails or returns digits in why", async () => {
    const s = makeSyntheticScenario();
    const failingLlm = new LlmClient({
      config: { ...fastConfig.llm, mode: "live" },
      transport: async () => {
        throw new Error("Simulated Groq outage");
      },
    });

    const plan = await buildPlan({
      brief: BRIEF,
      asOf: s.asOf,
      predictions: s.predictions,
      trends: s.forecasts,
      topics: s.topicMap,
      audit: s.audits,
      fit: s.fits,
      creators: s.creators,
      snapshotPosts: s.posts,
      config: fastConfig,
      llm: failingLlm,
    });

    const c2 = plan.creators.find((c) => c.creator_id === "c2");
    expect(c2?.posts).toBe(1);
    const d2 = plan.disagreements.find((d) => d.creator_id === "c2");
    expect(d2?.decision).toBe("one_post");
    expect(/\d/.test(d2?.why ?? "")).toBe(false);
  });

  it("skips auditor disagreement rules when auditor is removed (null)", async () => {
    const s = makeSyntheticScenario();
    const plan = await buildPlan({
      brief: BRIEF,
      asOf: s.asOf,
      predictions: s.predictions,
      trends: s.forecasts,
      topics: s.topicMap,
      audit: null,
      fit: s.fits,
      creators: s.creators,
      snapshotPosts: s.posts,
      config: fastConfig,
    });

    // Without auditor, c1 (highest views) is freely selected with up to 3 posts
    const c1 = plan.creators.find((c) => c.creator_id === "c1");
    expect(c1).toBeDefined();
    expect(c1!.posts).toBeGreaterThanOrEqual(2);
    expect(plan.disagreements.find((d) => d.creator_id === "c1")).toBeUndefined();
  });
});