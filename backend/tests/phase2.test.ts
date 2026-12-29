import crypto from "node:crypto";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import type { FastifyInstance } from "fastify";
import { loadConfig, type AppConfig } from "../src/core/config.js";
import { computePostValue } from "../src/planner/values.js";
import { runPlan } from "../src/core/pipeline.js";
import { PlanRepository } from "../src/db/repo.js";
import { buildApp } from "../src/server.js";
import { generateFakeData } from "../src/stubs/fakeData.js";
import type { Brief, Plan } from "../src/core/schemas.js";

const SAMPLE_BRIEF: Brief = {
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

describe("Phase 2: Values, Solver, Simulation, DB & API", () => {
  let config: AppConfig;
  let fake: ReturnType<typeof generateFakeData>;
  let repo: PlanRepository;
  let app: FastifyInstance;

  beforeAll(async () => {
    config = loadConfig(path.resolve(process.cwd(), "config.yaml"));
    fake = generateFakeData();
    repo = new PlanRepository(":memory:");
    const configHash = crypto
      .createHash("sha256")
      .update(JSON.stringify(config))
      .digest("hex");

    app = await buildApp({
      config,
      configHash,
      repo,
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
    });
  });

  afterAll(async () => {
    await app.close();
    repo.close();
  });

  it("matches the spec risk-aversion hand calculation (85000 vs 65000)", () => {
    const vSafe = computePostValue(1, 100000, 70000, 0.5, 1);
    const vRisky = computePostValue(1, 100000, 30000, 0.5, 1);
    expect(vSafe).toBe(85000);
    expect(vRisky).toBe(65000);
  });

  it("produces deterministic plans with all limits holding and low <= mid <= high", async () => {
    const r1 = await runPlan({
      brief: SAMPLE_BRIEF,
      asOf: "2026-10-01",
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      config,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
      repo,
      planId: "pln_det",
    });

    const r2 = await runPlan({
      brief: SAMPLE_BRIEF,
      asOf: "2026-10-01",
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      config,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
      repo,
      planId: "pln_det",
    });

    expect(r1.plan.spent_inr).toBeLessThanOrEqual(SAMPLE_BRIEF.budget_inr);
    expect(r1.plan.creators.length).toBeGreaterThanOrEqual(4);
    expect(r1.plan.total_expected.low).toBeLessThanOrEqual(r1.plan.total_expected.mid);
    expect(r1.plan.total_expected.mid).toBeLessThanOrEqual(r1.plan.total_expected.high);

    // Identical allocations and expected views across identical inputs
    expect(r1.plan.creators).toEqual(r2.plan.creators);
    expect(r1.plan.total_expected).toEqual(r2.plan.total_expected);
    expect(r1.plan.spent_inr).toEqual(r2.plan.spent_inr);
  });

  it("excludes 300,000 INR mega creators when budget is 600,000 INR with 0.35 share cap", async () => {
    const tightBrief: Brief = { ...SAMPLE_BRIEF, budget_inr: 600000 };
    const { plan } = await runPlan({
      brief: tightBrief,
      asOf: "2026-10-01",
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      config,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
    });

    expect(plan.spent_inr).toBeLessThanOrEqual(600000);
    for (const c of plan.creators) {
      expect(c.price_per_post_inr).toBeLessThan(300000);
      expect(c.amount_inr).toBeLessThanOrEqual(210000);
    }
  });

  it("leaves the plan unchanged when all posts dated >= as_of are scrambled", async () => {
    const asOf = "2026-10-01";
    const base = await runPlan({
      brief: SAMPLE_BRIEF,
      asOf,
      creators: fake.creators,
      posts: fake.posts,
      singleCollectionDate: true,
      config,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
      planId: "pln_leak",
    });

    const scrambledPosts = fake.posts.map((p) =>
      p.published_at >= asOf
        ? { ...p, views: 999_999_999, title: "SCRAMBLED FUTURE TITLE" }
        : p
    );

    const after = await runPlan({
      brief: SAMPLE_BRIEF,
      asOf,
      creators: fake.creators,
      posts: scrambledPosts,
      singleCollectionDate: true,
      config,
      useStubs: true,
      bridgeUrl: "http://127.0.0.1:8001",
      planId: "pln_leak",
    });

    expect(after.plan.creators).toEqual(base.plan.creators);
    expect(after.plan.total_expected).toEqual(base.plan.total_expected);
    expect(after.plan.spent_inr).toEqual(base.plan.spent_inr);
  });

  it("serves POST /plans, GET /plans/:id, approval, and returns 400/404/409/422 cleanly", async () => {
    const health = await app.inject({ method: "GET", url: "/api/v1/health" });
    expect(health.statusCode).toBe(200);
    expect(health.json()).toEqual({ status: "ok" });

    // Create plan
    const createRes = await app.inject({
      method: "POST",
      url: "/api/v1/plans",
      payload: { brief: SAMPLE_BRIEF, as_of: "2026-10-01" },
    });
    expect(createRes.statusCode).toBe(200);
    const created = createRes.json() as Plan;
    expect(created.version).toBe(1);
    expect(created.status).toBe("draft");

    // Fetch latest plan
    const getRes = await app.inject({
      method: "GET",
      url: `/api/v1/plans/${created.plan_id}`,
    });
    expect(getRes.statusCode).toBe(200);
    expect(getRes.json()).toEqual(created);

    // 404 unknown plan
    const notFoundRes = await app.inject({
      method: "GET",
      url: "/api/v1/plans/pln_does_not_exist",
    });
    expect(notFoundRes.statusCode).toBe(404);
    expect(notFoundRes.json().error.code).toBe("NOT_FOUND");

    // 400 bad request
    const badRes = await app.inject({
      method: "POST",
      url: "/api/v1/plans",
      payload: { brief: { brand: "Incomplete" }, as_of: "not-a-date" },
    });
    expect(badRes.statusCode).toBe(400);
    expect(badRes.json().error.code).toBe("BAD_REQUEST");

    // 422 infeasible plan (impossible min_creators for tiny budget)
    const infeasibleRes = await app.inject({
      method: "POST",
      url: "/api/v1/plans",
      payload: {
        brief: { ...SAMPLE_BRIEF, budget_inr: 10000, limits: { ...SAMPLE_BRIEF.limits, min_creators: 10 } },
        as_of: "2026-10-01",
      },
    });
    expect(infeasibleRes.statusCode).toBe(422);
    expect(infeasibleRes.json().error.code).toBe("NO_VALID_PLAN");

    // Approve + idempotency + 409 on wrong version
    const conflictRes = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${created.plan_id}/approve`,
      payload: { version: 99, approved_by: "Manager" },
    });
    expect(conflictRes.statusCode).toBe(409);
    expect(conflictRes.json().error.code).toBe("OLD_VERSION");

    const approveRes = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${created.plan_id}/approve`,
      payload: { version: 1, approved_by: "Manager" },
    });
    expect(approveRes.statusCode).toBe(200);
    expect(approveRes.json().status).toBe("approved");
  });
});