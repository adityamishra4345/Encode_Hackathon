const API_BASE = (
  import.meta.env.VITE_API_URL || "http://localhost:8000/api/v1"
).replace(/\/+$/, "");
const USE_MOCK =
  String(import.meta.env.VITE_USE_MOCK || "").toLowerCase() === "true";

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
  spent_inr: 460000,
  total_expected: { low: 620000, mid: 940000, high: 1410000 },
  creators: [
    {
      creator_id: "c_102",
      name: "Aarav Vlogs",
      followers: 120000,
      posts: 2,
      price_per_post_inr: 40000,
      amount_inr: 80000,
      usual_result: 84000,
      expected: { low: 110000, mid: 180000, high: 290000 },
      trust: 0.91,
      flags: [],
      reasons: ["Recent posts beat this creator's usual result"],
      evidence: [{ type: "post", id: "v_553", note: "Skincare routine" }],
    },
  ],
  rejected: [
    {
      creator_id: "c_230",
      name: "Spike Creator",
      reason: "Unexplained view spike",
      trust: 0.32,
      flags: ["view_spike"],
    },
  ],
  disagreements: [
    {
      creator_id: "c_230",
      trend_scout: "Topic is growing",
      influencer_intel: "High expected result",
      campaign_auditor: "Low trust",
      decision: "rejected",
      why: "The spike makes the past numbers unreliable",
    },
  ],
  would_change_if: ["c_230 posts normally for four more weeks"],
  meta: { llm_model: "mock-planner-v1", llm_cost_inr: 0, seconds: 0.4 },
};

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

export const planClient = {
  isMock: USE_MOCK,
  apiBase: API_BASE,
  health: () =>
    USE_MOCK ? Promise.resolve({ status: "ok (mock)" }) : request("/health"),
  parseBrief: (text) =>
    USE_MOCK
      ? Promise.resolve({ ...SAMPLE_BRIEF, goal: text || SAMPLE_BRIEF.goal })
      : request("/briefs/parse", { method: "POST", body: { text } }),
  createPlan: (brief, as_of) =>
    USE_MOCK
      ? Promise.resolve({
          ...SAMPLE_PLAN,
          brief,
          as_of,
          version: 1,
          status: "draft",
        })
      : request("/plans", { method: "POST", body: { brief, as_of } }),
  getPlan: (planId) =>
    USE_MOCK
      ? Promise.resolve(SAMPLE_PLAN)
      : request(`/plans/${encodeURIComponent(planId)}`),
  sendMessage: (planId, message, version) =>
    USE_MOCK
      ? Promise.resolve({
          reply: "Mock mode: no changes.",
          plan_changed: false,
          changes: [],
          plan: SAMPLE_PLAN,
        })
      : request(`/plans/${encodeURIComponent(planId)}/messages`, {
          method: "POST",
          body: { message, version },
        }),
  approvePlan: (planId, version, approved_by) =>
    USE_MOCK
      ? Promise.resolve({
          ...SAMPLE_PLAN,
          version,
          status: "approved",
          approved_by,
        })
      : request(`/plans/${encodeURIComponent(planId)}/approve`, {
          method: "POST",
          body: { version, approved_by },
        }),
};
