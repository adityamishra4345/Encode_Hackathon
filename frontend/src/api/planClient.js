const API_BASE = (
  import.meta.env.VITE_API_BASE_URL ||
  import.meta.env.VITE_API_URL ||
  "/api/v1"
).replace(/\/+$/, "");
const USE_MOCK =
  String(import.meta.env.VITE_USE_MOCK ?? "false").toLowerCase() === "true";

export const DEFAULT_LIMITS = {
  min_creators: 4,
  max_mega_creators: 2,
  max_posts_per_creator: 3,
  max_share_per_creator: 0.35,
};

export const SAMPLE_BRIEF = {
  brand: "Sunscreen for daily use",
  goal: "Reach first-time buyers",
  audience: "Ages 18 to 30",
  topics: ["skincare", "beauty", "outdoor life"],
  avoid: ["medical claims"],
  budget_inr: 1000000,
  limits: { ...DEFAULT_LIMITS },
  exclude_creator_ids: [],
};

export const SAMPLE_PLAN = {
  plan_id: "pln_001",
  version: 1,
  status: "draft",
  as_of: "2026-10-01",
  brief: { ...SAMPLE_BRIEF },
  spent_inr: 951000,
  total_expected: { low: 980000, mid: 1250000, high: 1720000 },
  creators: [
    {
      creator_id: "c_101",
      name: "Creator A",
      followers: 120000,
      posts: 3,
      price_per_post_inr: 40000,
      amount_inr: 120000,
      usual_result: 60000,
      expected: { low: 130000, mid: 210000, high: 330000 },
      trust: 0.91,
      flags: [],
      reasons: ["Sample reason: recent posts beat the usual result"],
      evidence: [{ type: "post", id: "sample_c_101", note: "Sample post" }],
    },
    {
      creator_id: "c_102",
      name: "Creator B",
      followers: 300000,
      posts: 2,
      price_per_post_inr: 120000,
      amount_inr: 240000,
      usual_result: 110000,
      expected: { low: 170000, mid: 260000, high: 420000 },
      trust: 0.84,
      flags: [],
      reasons: ["Sample reason: recent posts beat the usual result"],
      evidence: [{ type: "post", id: "sample_c_102", note: "Sample post" }],
    },
    {
      creator_id: "c_103",
      name: "Creator C",
      followers: 1400000,
      posts: 1,
      price_per_post_inr: 300000,
      amount_inr: 300000,
      usual_result: 420000,
      expected: { low: 250000, mid: 400000, high: 610000 },
      trust: 0.78,
      flags: [],
      reasons: ["Sample reason: recent posts beat the usual result"],
      evidence: [{ type: "post", id: "sample_c_103", note: "Sample post" }],
    },
    {
      creator_id: "c_104",
      name: "Creator D",
      followers: 80000,
      posts: 3,
      price_per_post_inr: 40000,
      amount_inr: 120000,
      usual_result: 35000,
      expected: { low: 70000, mid: 120000, high: 240000 },
      trust: 0.73,
      flags: [],
      reasons: ["Sample reason: recent posts beat the usual result"],
      evidence: [{ type: "post", id: "sample_c_104", note: "Sample post" }],
    },
    {
      creator_id: "c_105",
      name: "Creator E",
      followers: 30000,
      posts: 3,
      price_per_post_inr: 12000,
      amount_inr: 36000,
      usual_result: 14000,
      expected: { low: 28000, mid: 47000, high: 80000 },
      trust: null,
      flags: [],
      reasons: ["Sample reason: recent posts beat the usual result"],
      evidence: [{ type: "post", id: "sample_c_105", note: "Sample post" }],
    },
    {
      creator_id: "c_107",
      name: "Creator G",
      followers: 8000,
      posts: 3,
      price_per_post_inr: 5000,
      amount_inr: 15000,
      usual_result: 4000,
      expected: { low: 7000, mid: 13000, high: 26000 },
      trust: 0.69,
      flags: [],
      reasons: ["Sample reason: recent posts beat the usual result"],
      evidence: [{ type: "post", id: "sample_c_107", note: "Sample post" }],
    },
    {
      creator_id: "c_108",
      name: "Creator H",
      followers: 600000,
      posts: 1,
      price_per_post_inr: 120000,
      amount_inr: 120000,
      usual_result: 190000,
      expected: { low: 120000, mid: 200000, high: 310000 },
      trust: 0.81,
      flags: [],
      reasons: ["Sample reason: recent posts beat the usual result"],
      evidence: [{ type: "post", id: "sample_c_108", note: "Sample post" }],
    },
  ],
  rejected: [
    {
      creator_id: "c_106",
      name: "Creator B",
      reason: "Unexplained view spike",
      trust: null,
      flags: ["view_spike"],
    },
  ],
  disagreements: [
    {
      creator_id: "c_106",
      trend_scout: "Topic is growing",
      influencer_intel: "High expected result",
      campaign_auditor: "Low trust",
      decision: "rejected",
      why: "The spike makes the past numbers unreliable",
    },
  ],
  would_change_if: ["Creator B meets cadence and audience thresholds on the next refresh"],
  meta: { llm_model: "mock-planner-v1", llm_cost_inr: 0, seconds: 0.4 },
};

function inferBriefFromText(text) {
  const cleaned = String(text || "").trim();
  const budgetMatch = cleaned.match(/budget\s+(\d+)\s*lakh/i);
  const base = structuredClone(SAMPLE_BRIEF);
  base.budget_inr = budgetMatch
    ? Number(budgetMatch[1]) * 100000
    : SAMPLE_BRIEF.budget_inr;
  if (/headset|gaming/i.test(cleaned)) {
    base.brand = "Budget gaming headset";
    base.goal = "Launch awareness for students";
    base.audience = "Students";
    base.topics = ["gaming", "technology reviews"];
    base.avoid = ["violent content", "adult content"];
  } else if (/protein|snack/i.test(cleaned)) {
    base.brand = "High-protein snack";
    base.goal = "Drive repeat purchase";
    base.audience = "Working adults";
    base.topics = ["fitness", "cooking", "daily routines"];
    base.avoid = ["extreme dieting"];
  }
  return base;
}
async function request(path, { method = "GET", body, timeoutMs = 60000 } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${API_BASE}${path}`, {
      method,
      headers: { "Content-Type": "application/json" },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(
        payload?.error?.message ||
          payload?.detail ||
          `Request failed (${res.status})`,
      );
      err.status = res.status;
      err.code = payload?.error?.code || `HTTP_${res.status}`;
      throw err;
    }
    return payload;
  } catch (err) {
    if (err?.name === "AbortError") {
      const timeoutErr = new Error("Plan request timed out after 60 seconds.");
      timeoutErr.code = "TIMEOUT";
      throw timeoutErr;
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

let mockPlan = structuredClone(SAMPLE_PLAN);
const mock = (value) => Promise.resolve(structuredClone(value));

export const planClient = {
  isMock: USE_MOCK,
  apiBase: API_BASE,
  health: () => (USE_MOCK ? mock({ status: "ok (mock)" }) : request("/health")),
  parseBrief: (text) =>
    USE_MOCK
      ? mock(inferBriefFromText(text))
      : request("/briefs/parse", { method: "POST", body: { text } }),
  createPlan: (brief, as_of) => {
    if (!USE_MOCK) {
      return request("/plans", { method: "POST", body: { brief, as_of } });
    }
    mockPlan = {
      ...structuredClone(SAMPLE_PLAN),
      version: 1,
      status: "draft",
      as_of,
      brief: {
        ...brief,
        budget_inr: brief?.budget_inr ?? SAMPLE_BRIEF.budget_inr,
      },
    };
    delete mockPlan.approved_by;
    return mock(mockPlan);
  },
  getPlan: (planId) =>
    USE_MOCK ? mock(mockPlan) : request(`/plans/${encodeURIComponent(planId)}`),
  sendMessage: (planId, message, version) =>
    USE_MOCK
      ? mock({
          reply:
            "This is sample mode, so the plan stays the same. Connect the live API to get real answers.",
          plan_changed: false,
          changes: [],
          plan: mockPlan,
        })
      : request(`/plans/${encodeURIComponent(planId)}/messages`, {
          method: "POST",
          body: { message, version },
        }),
  approvePlan: (planId, version, approved_by) => {
    if (!USE_MOCK) {
      return request(`/plans/${encodeURIComponent(planId)}/approve`, {
        method: "POST",
        body: { version, approved_by },
      });
    }
    mockPlan = { ...mockPlan, status: "approved", approved_by };
    return mock(mockPlan);
  },
};
