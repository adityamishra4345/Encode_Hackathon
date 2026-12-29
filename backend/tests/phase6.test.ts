import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { runAgents } from "../src/core/agents.js";
import { loadConfig } from "../src/core/config.js";
import { buildPlan } from "../src/core/pipeline.js";
import type { Brief, Plan } from "../src/core/schemas.js";
import { snapshot } from "../src/core/snapshot.js";
import { PlanRepository } from "../src/db/repo.js";
import { LlmClient } from "../src/llm/groq.js";
import { analyzeInfeasibility } from "../src/planner/infeasible.js";
import { buildApp } from "../src/server.js";
import { generateFakeData } from "../src/stubs/fakeData.js";

const config = loadConfig(path.resolve(process.cwd(), "config.yaml"));

const BASE_BRIEF: Brief = {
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

describe("Phase 6: explanations and infeasibility slack solves", () => {
  let repo: PlanRepository | null = null;

  afterEach(() => {
    repo?.close();
    repo = null;
  });

  it("populates reasons, real post evidence, top-5 rejected, disagreement impact, and would_change_if", async () => {
    const fake = generateFakeData({ numCreators: 60, postsPerCreator: 40 });
    const asOf = "2026-10-15";
    const snap = snapshot(fake.posts, asOf, true);
    const snapPostIds = new Set(snap.map((p) => p.post_id));

    const agents = await runAgents({
      snapshotPosts: snap,
      brief: BASE_BRIEF,
      asOf,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
    });

    const plan = await buildPlan({
      brief: BASE_BRIEF,
      asOf,
      predictions: agents.predictions!,
      trends: agents.forecasts,
      topics: agents.topicMap,
      audit: agents.audit,
      fit: agents.fit,
      creators: fake.creators,
      snapshotPosts: snap,
      config,
    });

    // 13.1 Reasons & Evidence
    expect(plan.creators.length).toBeGreaterThanOrEqual(4);
    for (const c of plan.creators) {
      expect(c.reasons.length).toBeGreaterThanOrEqual(1);
      expect(c.reasons.length).toBeLessThanOrEqual(3);
      expect(c.evidence.length).toBeGreaterThanOrEqual(1);
      expect(c.evidence.length).toBeLessThanOrEqual(3);
      for (const ev of c.evidence) {
        expect(ev.type).toBe("post");
        expect(snapPostIds.has(ev.id)).toBe(true);
        expect(ev.note.length).toBeLessThanOrEqual(80);
      }
    }

    // 13.2 Rejected (up to 5 unchosen creators with non-empty reasons)
    expect(plan.rejected.length).toBe(5);
    const chosenIds = new Set(plan.creators.map((c) => c.creator_id));
    for (const r of plan.rejected) {
      expect(chosenIds.has(r.creator_id)).toBe(false);
      expect(r.reason.length).toBeGreaterThan(0);
    }

    // 13.3 Disagreements carry impact text when capped creators were in uncapped solve
    for (const d of plan.disagreements) {
      expect(d.why.length).toBeGreaterThan(10);
    }

    // 13.4 would_change_if (1 to 3 counterfactuals)
    expect(plan.would_change_if.length).toBeGreaterThanOrEqual(1);
    expect(plan.would_change_if.length).toBeLessThanOrEqual(3);
  });

  it("acceptance: every suggested single relaxation makes an infeasible plan feasible", async () => {
    const fake = generateFakeData({ numCreators: 40, postsPerCreator: 40 });
    const asOf = "2026-10-15";
    const snap = snapshot(fake.posts, asOf, true);

    const agents = await runAgents({
      snapshotPosts: snap,
      brief: BASE_BRIEF,
      asOf,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
    });

    // Tight budget (₹18,000) with min_creators=4 (cheapest band is ₹5,000 -> needs >= ₹20,000)
    // This makes budget and min_creators relaxations feasible, and tests the share cap too.
    const infeasibleBrief: Brief = {
      ...BASE_BRIEF,
      budget_inr: 18000,
      limits: {
        min_creators: 4,
        max_mega_creators: 2,
        max_posts_per_creator: 3,
        max_share_per_creator: 0.35,
      },
    };

    const analysis = await analyzeInfeasibility({
      creators: fake.creators,
      snapshotPosts: snap,
      brief: infeasibleBrief,
      asOf,
      predictions: agents.predictions!,
      trends: agents.forecasts,
      topics: agents.topicMap,
      audit: agents.audit,
      fit: agents.fit,
      config,
    });

    expect(analysis.suggestions.length).toBeGreaterThanOrEqual(2);
    expect(analysis.message).toContain("Options to make a plan feasible");

    // Verify EACH suggested relaxation actually produces a valid plan!
    for (const suggestion of analysis.suggestions) {
      const plan = await buildPlan({
        brief: suggestion.relaxedBrief,
        asOf,
        predictions: agents.predictions!,
        trends: agents.forecasts,
        topics: agents.topicMap,
        audit: agents.audit,
        fit: agents.fit,
        creators: fake.creators,
        snapshotPosts: snap,
        config,
      });
      expect(plan.creators.length).toBeGreaterThanOrEqual(
        suggestion.relaxedBrief.limits.min_creators
      );
      expect(plan.spent_inr).toBeLessThanOrEqual(suggestion.relaxedBrief.budget_inr);
    }
  });

  it("acceptance: combined relaxation works when no single relaxation suffices", async () => {
    const fake = generateFakeData({ numCreators: 25, postsPerCreator: 40 });
    const asOf = "2026-10-15";
    const snap = snapshot(fake.posts, asOf, true);

    // Force only 2 mega creators to fit the brief -> requires both lower min_creators AND higher budget/share/mega
    const megaCreators = fake.creators.filter((c) => c.followers >= config.mega_followers).slice(0, 2);
    const megaIds = new Set(megaCreators.map((c) => c.creator_id));

    const agents = await runAgents({
      snapshotPosts: snap,
      brief: BASE_BRIEF,
      asOf,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
    });

    const restrictedFit = fake.creators.map((c) => ({
      creator_id: c.creator_id,
      fits: megaIds.has(c.creator_id),
      reason: megaIds.has(c.creator_id) ? "Fits" : "Off-topic",
    }));
    const cleanAudit = fake.creators.map((c) => ({
      creator_id: c.creator_id,
      trust: 0.9,
      flags: [],
      evidence: [],
    }));

    const impossibleBrief: Brief = {
      ...BASE_BRIEF,
      budget_inr: 200000, // less than one mega post (₹3,00,000)
      limits: {
        min_creators: 4, // more than the 2 fitting creators
        max_mega_creators: 0, // blocks all mega creators
        max_posts_per_creator: 3,
        max_share_per_creator: 0.35,
      },
    };

    const analysis = await analyzeInfeasibility({
      creators: fake.creators,
      snapshotPosts: snap,
      brief: impossibleBrief,
      asOf,
      predictions: agents.predictions!,
      trends: agents.forecasts,
      topics: agents.topicMap,
      audit: cleanAudit,
      fit: restrictedFit,
      config,
    });

    expect(analysis.suggestions.length).toBe(1);
    expect(analysis.suggestions[0]!.type).toBe("combined");

    // Combined suggestion must make the plan feasible
    const plan = await buildPlan({
      brief: analysis.suggestions[0]!.relaxedBrief,
      asOf,
      predictions: agents.predictions!,
      trends: agents.forecasts,
      topics: agents.topicMap,
      audit: cleanAudit,
      fit: restrictedFit,
      creators: fake.creators,
      snapshotPosts: snap,
      config,
    });
    expect(plan.spent_inr).toBeLessThanOrEqual(
      analysis.suggestions[0]!.relaxedBrief.budget_inr
    );
  });

  it("returns HTTP 422 NO_VALID_PLAN with relaxation options and preserves old plan version on failed change", async () => {
    repo = new PlanRepository(":memory:");
    const fake = generateFakeData({ numCreators: 40, postsPerCreator: 40 });
    const llmOff = new LlmClient({ config: { ...config.llm, mode: "off" }, repo });

    const app = await buildApp({
      config,
      configHash: "test-hash",
      repo,
      llm: llmOff,
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
    });

    // 1. Create valid v1
    const createRes = await app.inject({
      method: "POST",
      url: "/api/v1/plans",
      payload: { brief: BASE_BRIEF, as_of: "2026-10-15" },
    });
    expect(createRes.statusCode).toBe(200);
    const v1 = createRes.json() as Plan;
    expect(v1.version).toBe(1);

    // 2. Request an infeasible budget cut -> 422 NO_VALID_PLAN with options
    const badChange = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/messages`,
      payload: { message: "Cut the budget to ₹10,000", version: 1 },
    });
    expect(badChange.statusCode).toBe(422);
    const errBody = badChange.json();
    expect(errBody.error.code).toBe("NO_VALID_PLAN");
    expect(errBody.error.message).toContain("Options to make a plan feasible");

    // 3. Old version v1 is preserved unchanged
    const latestRes = await app.inject({
      method: "GET",
      url: `/api/v1/plans/${v1.plan_id}`,
    });
    expect(latestRes.statusCode).toBe(200);
    const latest = latestRes.json() as Plan;
    expect(latest.version).toBe(1);
    expect(latest.brief.budget_inr).toBe(1000000);

    await app.close();
  });
});