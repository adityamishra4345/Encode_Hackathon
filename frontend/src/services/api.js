const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(
  /\/+$/,
  "",
);

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }

  if (!res.ok) {
    const code = data?.error?.code || "INTERNAL";
    const message = data?.error?.message || text || `HTTP ${res.status}`;
    throw new ApiError(res.status, code, message);
  }

  return data;
}

export function checkHealth() {
  return request("/health");
}

export function parseBrief(text) {
  return request("/briefs/parse", {
    method: "POST",
    body: JSON.stringify({ text }),
  });
}

export function createPlan(brief, asOf = "2026-10-02") {
  return request("/plans", {
    method: "POST",
    body: JSON.stringify({ brief, as_of: asOf }),
  });
}

export function getPlan(planId) {
  return request(`/plans/${encodeURIComponent(planId)}`);
}

export function sendPlanMessage(planId, message, version) {
  return request(`/plans/${encodeURIComponent(planId)}/messages`, {
    method: "POST",
    body: JSON.stringify({ message, version }),
  });
}

export function approvePlan(planId, version, approvedBy = "Brand Manager") {
  return request(`/plans/${encodeURIComponent(planId)}/approve`, {
    method: "POST",
    body: JSON.stringify({ version, approved_by: approvedBy }),
  });
}
