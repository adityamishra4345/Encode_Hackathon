import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { loadConfig } from "../src/core/config.js";
import type { Brief, Plan, Reply } from "../src/core/schemas.js";
import { PlanRepository } from "../src/db/repo.js";
import { parseBrief, parseMoneyInr } from "../src/llm/brief.js";
import { LlmClient } from "../src/llm/groq.js";
import {
  findViolation,
  formatInr,
  guard,
  renderGuardedAnswer,
  safeReply,
} from "../src/llm/guard.js";
import { buildApp } from "../src/server.js";
import { generateFakeData } from "../src/stubs/fakeData.js";

const config = loadConfig(path.resolve(process.cwd(), "config.yaml"));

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

describe("Phase 5: brief parsing, answer guard, chat, and approval", () => {
  let repo: PlanRepository | null = null;

  afterEach(() => {
    repo?.close();
    repo = null;
  });

  it("parses Indian currency formats and lets code override disagreeing LLM budgets", async () => {
    expect(parseMoneyInr("Cut the budget to ₹6,00,000")).toBe(600000);
    expect(parseMoneyInr("We have 6 lakh for this launch")).toBe(600000);
    expect(parseMoneyInr("Budget is 1 crore")).toBe(10000000);
    expect(parseMoneyInr("Spend 600000 on skincare")).toBe(600000);
    expect(parseMoneyInr("Keep it at 600k")).toBe(600000);

    const llm = new LlmClient({
      config: { ...config.llm, mode: "live" },
      transport: async () => ({
        content: JSON.stringify({
          brand: "Daily Sunscreen",
          goal: "Reach first-time buyers",
          audience: "Ages 18 to 30",
          topics: ["skincare", "beauty"],
          avoid: ["medical claims"],
          budget_inr: 999999,
          limits: {
            min_creators: null,
            max_mega_creators: null,
            max_posts_per_creator: null,
            max_share_per_creator: null,
          },
          exclude_creator_ids: [],
        }),
        tokens_in: 100,
        tokens_out: 60,
      }),
    });

    const { brief, usedFallback } = await parseBrief({
      text: "Sunscreen launch for ages 18 to 30, budget 6 lakh, avoid medical claims.",
      config,
      llm,
    });

    expect(usedFallback).toBe(false);
    expect(brief.budget_inr).toBe(600000);
    expect(brief.limits.min_creators).toBe(4);
  });

  it("blocks invented digits, number words, and unknown placeholders in the answer guard", async () => {
    const facts = {
      spent: { kind: "rupees" as const, value: 600000 },
      c1_name: { kind: "text" as const, value: "Creator 1" },
      c1_low: { kind: "views" as const, value: 45000 },
    };

    expect(findViolation("We spent {spent} on {c1_name} for {c1_low} views.", facts)).toBeNull();
    expect(findViolation("We spent 500000 on {c1_name}.", facts)).toMatch(/digit/i);
    expect(findViolation("We picked two creators including {c1_name}.", facts)).toMatch(/number word/i);
    expect(findViolation("Budget is six lakh.", facts)).toMatch(/number word/i);
    expect(findViolation("Spend is {unknown_key}.", facts)).toMatch(/unknown placeholder/i);

    const ok = guard("We spent ₹{spent} on {c1_name} ({c1_low} views).", facts);
    expect(ok.ok).toBe(true);
    if (ok.ok) {
      expect(ok.text).toBe("We spent ₹6,00,000 on Creator 1 (45,000 views).");
    }

    // Invented digit in LLM output triggers template fallback
    const badLlm = new LlmClient({
      config: { ...config.llm, mode: "live" },
      transport: async () => ({
        content: JSON.stringify({
          reply: "We spent 999999 rupees on {c1_name}.",
        }),
        tokens_in: 50,
        tokens_out: 20,
      }),
    });

    const rendered = await renderGuardedAnswer({
      question: "How much did we spend?",
      facts,
      fallbackTemplate: "Total spend is {spent} for {c1_name}.",
      llm: badLlm,
    });

    expect(rendered.usedTemplate).toBe(true);
    expect(rendered.text).toBe(`Total spend is ${formatInr(600000)} for Creator 1.`);

    const safe = safeReply("About 50% goes to {c1_name}.", facts, "Backed {c1_name}.");
    expect(safe.usedTemplate).toBe(true);
    expect(safe.reply).toBe("Backed Creator 1.");
  });

  it("handles /briefs/parse, /messages (explain, budget cut, why_not, out_of_scope), approval, and 409 on old version", async () => {
    repo = new PlanRepository(":memory:");
    const fake = generateFakeData({ numCreators: 60, postsPerCreator: 40 });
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

    // 1. Parse brief endpoint
    const parseRes = await app.inject({
      method: "POST",
      url: "/api/v1/briefs/parse",
      payload: { text: "Sunscreen for daily use, budget ₹10,00,000, avoid medical claims." },
    });
    expect(parseRes.statusCode).toBe(200);
    const parsedBrief = parseRes.json() as Brief;
    expect(parsedBrief.budget_inr).toBe(1000000);

    // 2. Create plan v1
    const createRes = await app.inject({
      method: "POST",
      url: "/api/v1/plans",
      payload: { brief: SAMPLE_BRIEF, as_of: "2026-10-15" },
    });
    expect(createRes.statusCode).toBe(200);
    const v1 = createRes.json() as Plan;
    expect(v1.version).toBe(1);
    expect(v1.status).toBe("draft");

    // 3. Explain message (does not change plan)
    const explainRes = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/messages`,
      payload: { message: "Explain this plan", version: 1 },
    });
    expect(explainRes.statusCode).toBe(200);
    const explainBody = explainRes.json() as Reply;
    expect(explainBody.plan_changed).toBe(false);
    expect(explainBody.plan.version).toBe(1);
    expect(explainBody.reply).toContain("₹");

    // 4. Approve v1 (and confirm idempotency)
    const approveRes = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/approve`,
      payload: { version: 1, approved_by: "Brand Manager" },
    });
    expect(approveRes.statusCode).toBe(200);
    const approvedV1 = approveRes.json() as Plan;
    expect(approvedV1.status).toBe("approved");

    const repeatApprove = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/approve`,
      payload: { version: 1, approved_by: "Brand Manager" },
    });
    expect(repeatApprove.statusCode).toBe(200);
    expect((repeatApprove.json() as Plan).status).toBe("approved");

    // 5. Cut budget on approved v1 -> creates v2 draft, no 300k creator chosen at 600k & 0.35 share
    const cutRes = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/messages`,
      payload: { message: "Cut the budget to ₹6,00,000", version: 1 },
    });
    expect(cutRes.statusCode).toBe(200);
    const cutBody = cutRes.json() as Reply;
    expect(cutBody.plan_changed).toBe(true);
    expect(cutBody.changes).toEqual(["budget_inr: 1000000 to 600000"]);
    expect(cutBody.plan.version).toBe(2);
    expect(cutBody.plan.status).toBe("draft");
    expect(cutBody.plan.spent_inr).toBeLessThanOrEqual(600000);
    for (const c of cutBody.plan.creators) {
      expect(c.price_per_post_inr).toBeLessThan(300000);
    }

    // 6. Stale version (v1) on /messages -> 409 OLD_VERSION
    const staleMsg = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/messages`,
      payload: { message: "Explain this plan", version: 1 },
    });
    expect(staleMsg.statusCode).toBe(409);
    expect(staleMsg.json().error.code).toBe("OLD_VERSION");

    // 7. Stale version (v1) on /approve -> 409 OLD_VERSION
    const staleApprove = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/approve`,
      payload: { version: 1, approved_by: "Brand Manager" },
    });
    expect(staleApprove.statusCode).toBe(409);
    expect(staleApprove.json().error.code).toBe("OLD_VERSION");

    // 8. why_not for an unchosen creator does not bump version
    const unchosen = fake.creators.find(
      (c) => !cutBody.plan.creators.some((chosen) => chosen.creator_id === c.creator_id)
    )!;
    const whyNotRes = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/messages`,
      payload: { message: `Why not ${unchosen.name}?`, version: 2 },
    });
    expect(whyNotRes.statusCode).toBe(200);
    const whyNotBody = whyNotRes.json() as Reply;
    expect(whyNotBody.plan_changed).toBe(false);
    expect(whyNotBody.plan.version).toBe(2);
    expect(whyNotBody.reply).toContain(unchosen.name);

    // 9. out_of_scope returns fixed reply without changing plan
    const oosRes = await app.inject({
      method: "POST",
      url: `/api/v1/plans/${v1.plan_id}/messages`,
      payload: { message: "Tell me a joke about cats", version: 2 },
    });
    expect(oosRes.statusCode).toBe(200);
    expect((oosRes.json() as Reply).plan_changed).toBe(false);

    await app.close();
  });
});