import React, { useMemo, useState } from "react";
import {
  DEFAULT_LIMITS,
  SAMPLE_BRIEF,
  SAMPLE_PLAN,
  planClient,
} from "./api/planClient";

const SAMPLE_PROMPTS = [
  "We sell a daily sunscreen. Reach first-time buyers aged 18 to 30. Budget 10 lakh. No medical claims.",
  "Launch awareness for a budget gaming headset for students. Avoid violent or adult content. Budget 10 lakh.",
  "Repeat purchase for a high-protein snack for working adults. Avoid extreme dieting claims. Budget 6 lakh.",
];

const STEPS = ["brief", "confirm", "plan", "why", "chat", "approve"];

function formatInr(value) {
  return `₹${Math.round(Number(value ?? 0)).toLocaleString("en-IN")}`;
}

function formatViews(value) {
  const n = Number(value ?? 0);
  if (n >= 1000000) return `${(n / 1000000).toFixed(1)}M`;
  if (n >= 1000) return `${Math.round(n / 1000)}k`;
  return String(Math.round(n));
}

function priceBandLabel(followers) {
  const f = Number(followers ?? 0);
  if (f < 10000) return "Under 10k (₹5k)";
  if (f < 50000) return "10k–49k (₹12k)";
  if (f < 250000) return "50k–249k (₹40k)";
  if (f < 1000000) return "250k–999k (₹1.2L)";
  return "1M+ (₹3L)";
}

export default function App() {
  const [step, setStep] = useState("brief");
  const [briefText, setBriefText] = useState(SAMPLE_PROMPTS[0]);
  const [asOf, setAsOf] = useState("2026-10-01");
  const [draftBrief, setDraftBrief] = useState(SAMPLE_BRIEF);
  const [plan, setPlan] = useState(SAMPLE_PLAN);
  const [selectedCreatorId, setSelectedCreatorId] = useState(
    SAMPLE_PLAN.creators[0]?.creator_id || null,
  );

  const [messages, setMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [lastChanges, setLastChanges] = useState([]);
  const [approverName, setApproverName] = useState("");

  const [loading, setLoading] = useState(false);
  const [loadingLabel, setLoadingLabel] = useState("");
  const [error, setError] = useState(null);
  const [notice, setNotice] = useState(null);

  const selectedCreator = useMemo(() => {
    if (!plan?.creators?.length) return null;
    return (
      plan.creators.find((c) => c.creator_id === selectedCreatorId) ||
      plan.creators[0]
    );
  }, [plan, selectedCreatorId]);

  const disagreementsByCreator = useMemo(() => {
    const map = new Map();
    for (const d of plan?.disagreements || []) map.set(d.creator_id, d);
    return map;
  }, [plan]);

  function clearFeedback() {
    setError(null);
    setNotice(null);
  }

  async function handleParseBrief(e) {
    e?.preventDefault?.();
    clearFeedback();
    setLoading(true);
    setLoadingLabel("Parsing brief...");
    try {
      const parsed = await planClient.parseBrief(briefText);
      setDraftBrief({
        ...SAMPLE_BRIEF,
        ...parsed,
        limits: { ...DEFAULT_LIMITS, ...(parsed?.limits || {}) },
        topics: Array.isArray(parsed?.topics) ? parsed.topics : [],
        avoid: Array.isArray(parsed?.avoid) ? parsed.avoid : [],
        exclude_creator_ids: Array.isArray(parsed?.exclude_creator_ids)
          ? parsed.exclude_creator_ids
          : [],
      });
      setStep("confirm");
      setNotice("Brief parsed.");
    } catch (err) {
      setError({ code: err.code || "ERROR", message: err.message });
    } finally {
      setLoading(false);
      setLoadingLabel("");
    }
  }

  async function handleCreatePlan() {
    clearFeedback();
    setLoading(true);
    setLoadingLabel("Building spending plan (up to 60s)...");
    try {
      const created = await planClient.createPlan(draftBrief, asOf);
      setPlan(created);
      setSelectedCreatorId(created?.creators?.[0]?.creator_id || null);
      setLastChanges([]);
      setStep("plan");
      setNotice(`Plan ${created.plan_id} v${created.version} ready.`);
    } catch (err) {
      setError({ code: err.code || "ERROR", message: err.message });
    } finally {
      setLoading(false);
      setLoadingLabel("");
    }
  }

  async function handleRefreshLatestPlan() {
    if (!plan?.plan_id) return;
    clearFeedback();
    setLoading(true);
    setLoadingLabel("Syncing latest plan version...");
    try {
      const latest = await planClient.getPlan(plan.plan_id);
      setPlan(latest);
      setNotice(`Synced to v${latest.version}.`);
    } catch (err) {
      setError({ code: err.code || "ERROR", message: err.message });
    } finally {
      setLoading(false);
      setLoadingLabel("");
    }
  }

  async function handleSendChat(e) {
    e.preventDefault();
    const text = chatInput.trim();
    if (!text || !plan?.plan_id) return;
    clearFeedback();
    setLoading(true);
    setLoadingLabel("Asking co-pilot...");
    try {
      const res = await planClient.sendMessage(
        plan.plan_id,
        text,
        plan.version,
      );
      setMessages((prev) => [
        ...prev,
        { role: "manager", text },
        { role: "copilot", text: res.reply },
      ]);
      setChatInput("");
      if (res.plan_changed && res.plan) {
        setPlan(res.plan);
        setLastChanges(res.changes || []);
        setNotice(`Plan updated to v${res.plan.version}.`);
      }
    } catch (err) {
      setError({
        code: err.code || (err.status === 409 ? "OLD_VERSION" : "ERROR"),
        message: err.message,
      });
    } finally {
      setLoading(false);
      setLoadingLabel("");
    }
  }

  async function handleApprove(e) {
    e.preventDefault();
    if (!approverName.trim() || !plan?.plan_id) return;
    clearFeedback();
    setLoading(true);
    setLoadingLabel("Approving plan...");
    try {
      const approved = await planClient.approvePlan(
        plan.plan_id,
        plan.version,
        approverName.trim(),
      );
      setPlan(approved);
      setNotice(`Approved v${approved.version} by ${approverName.trim()}.`);
    } catch (err) {
      setError({
        code: err.code || (err.status === 409 ? "OLD_VERSION" : "ERROR"),
        message: err.message,
      });
    } finally {
      setLoading(false);
      setLoadingLabel("");
    }
  }

  const budget = plan?.brief?.budget_inr || draftBrief.budget_inr || 1;
  const maxShare =
    plan?.brief?.limits?.max_share_per_creator ??
    DEFAULT_LIMITS.max_share_per_creator;

  return (
    <div className="sir-shell p-4 md:p-6">
      <div className="mx-auto max-w-6xl space-y-4">
        <header className="sir-card flex flex-wrap items-center justify-between gap-3 p-4">
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-semibold">Spend It Right</h1>
              <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-teal-300">
                {planClient.isMock ? "MOCK MODE" : "LIVE API"}
              </span>
              <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-slate-300 sir-tabular">
                v{plan?.version ?? 1} · {plan?.status || "draft"}
              </span>
            </div>
            <p className="sir-muted text-xs">
              Plan {plan?.plan_id || "—"} · as_of {plan?.as_of || asOf}
            </p>
          </div>

          <nav className="flex flex-wrap gap-1.5">
            {STEPS.map((s) => (
              <button
                key={s}
                type="button"
                onClick={() => setStep(s)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium capitalize ${
                  step === s
                    ? "bg-indigo-500 text-white"
                    : "bg-slate-800 text-slate-300"
                }`}
              >
                {s}
              </button>
            ))}
          </nav>
        </header>

        {loading && (
          <div className="sir-card p-3 text-sm text-indigo-200">
            {loadingLabel}
          </div>
        )}

        {error && (
          <div className="sir-card flex flex-wrap items-center justify-between gap-2 border-rose-500/50 p-3 text-sm text-rose-200">
            <div>
              <strong className="mr-2 uppercase">{error.code}</strong>
              <span>{error.message}</span>
            </div>
            {error.code === "OLD_VERSION" && (
              <button
                type="button"
                onClick={handleRefreshLatestPlan}
                className="rounded bg-rose-500 px-2.5 py-1 text-xs text-white"
              >
                Sync Latest Version
              </button>
            )}
          </div>
        )}

        {notice && (
          <div className="sir-card border-teal-500/40 p-3 text-xs text-teal-200">
            {notice}
          </div>
        )}

        {step === "brief" && (
          <form onSubmit={handleParseBrief} className="sir-card space-y-4 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold">1. Brief</h2>
              <label className="text-xs sir-muted">
                as_of
                <input
                  type="date"
                  value={asOf}
                  onChange={(e) => setAsOf(e.target.value)}
                  className="ml-2 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-slate-100"
                />
              </label>
            </div>
            <textarea
              rows={4}
              value={briefText}
              onChange={(e) => setBriefText(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 text-sm text-slate-100"
            />
            <div className="flex flex-wrap gap-2">
              {SAMPLE_PROMPTS.map((sample) => (
                <button
                  key={sample}
                  type="button"
                  onClick={() => setBriefText(sample)}
                  className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-300"
                >
                  {sample.slice(0, 52)}…
                </button>
              ))}
            </div>
            <button
              type="submit"
              disabled={loading}
              className="rounded-lg bg-indigo-500 px-4 py-2 text-sm font-medium text-white"
            >
              Parse Brief
            </button>
          </form>
        )}

        {step === "confirm" && (
          <section className="sir-card space-y-4 p-5">
            <h2 className="text-base font-semibold">
              2. Confirm Brief & Limits
            </h2>
            <div className="grid gap-3 md:grid-cols-2">
              <label className="space-y-1 text-xs sir-muted">
                Brand
                <input
                  value={draftBrief.brand || ""}
                  onChange={(e) =>
                    setDraftBrief({ ...draftBrief, brand: e.target.value })
                  }
                  className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
                />
              </label>
              <label className="space-y-1 text-xs sir-muted">
                Budget (INR)
                <input
                  type="number"
                  value={draftBrief.budget_inr ?? 1000000}
                  onChange={(e) =>
                    setDraftBrief({
                      ...draftBrief,
                      budget_inr: Number(e.target.value) || 0,
                    })
                  }
                  className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 sir-tabular"
                />
              </label>
              <label className="space-y-1 text-xs sir-muted">
                Topics
                <input
                  value={(draftBrief.topics || []).join(", ")}
                  onChange={(e) =>
                    setDraftBrief({
                      ...draftBrief,
                      topics: e.target.value
                        .split(",")
                        .map((s) => s.trim())
                        .filter(Boolean),
                    })
                  }
                  className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
                />
              </label>
              <label className="space-y-1 text-xs sir-muted">
                Avoid
                <input
                  value={(draftBrief.avoid || []).join(", ")}
                  onChange={(e) =>
                    setDraftBrief({
                      ...draftBrief,
                      avoid: e.target.value
                        .split(",")
                        .map((s) => s.trim())
                        .filter(Boolean),
                    })
                  }
                  className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
                />
              </label>
            </div>
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              {[
                ["min_creators", "Min Creators"],
                ["max_mega_creators", "Max 1M+ Creators"],
                ["max_posts_per_creator", "Max Posts / Creator"],
                ["max_share_per_creator", "Max Share / Creator"],
              ].map(([key, label]) => (
                <label key={key} className="space-y-1 text-xs sir-muted">
                  {label}
                  <input
                    type="number"
                    step={key === "max_share_per_creator" ? "0.05" : "1"}
                    value={draftBrief.limits?.[key] ?? DEFAULT_LIMITS[key]}
                    onChange={(e) =>
                      setDraftBrief({
                        ...draftBrief,
                        limits: {
                          ...draftBrief.limits,
                          [key]: Number(e.target.value),
                        },
                      })
                    }
                    className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 sir-tabular"
                  />
                </label>
              ))}
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={handleCreatePlan}
                disabled={loading}
                className="rounded-lg bg-indigo-500 px-4 py-2 text-sm font-medium text-white"
              >
                Generate Plan
              </button>
              <button
                type="button"
                onClick={() => setStep("brief")}
                className="rounded-lg border border-slate-700 px-4 py-2 text-sm text-slate-300"
              >
                Back
              </button>
            </div>
          </section>
        )}

        {step === "plan" && (
          <section className="space-y-4">
            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              <div className="sir-card p-3.5">
                <div className="sir-muted text-xs">Spent</div>
                <div className="mt-1 text-base font-semibold sir-tabular">
                  {formatInr(plan?.spent_inr)}
                </div>
                <div className="sir-muted text-[11px] sir-tabular">
                  of {formatInr(budget)}
                </div>
              </div>
              <div className="sir-card p-3.5">
                <div className="sir-muted text-xs">Expected Views</div>
                <div className="mt-1 text-base font-semibold sir-tabular">
                  {formatViews(plan?.total_expected?.mid)}
                </div>
                <div className="sir-muted text-[11px] sir-tabular">
                  Likely between {formatViews(plan?.total_expected?.low)} and{" "}
                  {formatViews(plan?.total_expected?.high)}
                </div>
              </div>
              <div className="sir-card p-3.5">
                <div className="sir-muted text-xs">Creators</div>
                <div className="mt-1 text-base font-semibold sir-tabular">
                  {plan?.creators?.length || 0}
                </div>
                <div className="sir-muted text-[11px]">Min 4 required</div>
              </div>
              <div className="sir-card p-3.5">
                <div className="sir-muted text-xs">LLM Cost / Speed</div>
                <div className="mt-1 text-base font-semibold sir-tabular">
                  {formatInr(plan?.meta?.llm_cost_inr)}
                </div>
                <div className="sir-muted text-[11px] sir-tabular">
                  {plan?.meta?.seconds ?? "—"}s
                </div>
              </div>
            </div>

            {!plan?.creators?.length ? (
              <div className="sir-card p-6 text-center text-sm sir-muted">
                No creators returned.
              </div>
            ) : (
              <div className="grid gap-4 lg:grid-cols-3">
                <div className="space-y-2.5 lg:col-span-2">
                  {plan.creators.map((c, idx) => {
                    const share = budget > 0 ? c.amount_inr / budget : 0;
                    const active = selectedCreator?.creator_id === c.creator_id;
                    return (
                      <button
                        key={c.creator_id}
                        type="button"
                        onClick={() => setSelectedCreatorId(c.creator_id)}
                        className={`sir-card block w-full p-4 text-left ${active ? "border-indigo-400" : ""}`}
                      >
                        <div className="flex justify-between gap-2">
                          <div>
                            <span className="mr-2 rounded bg-slate-800 px-2 py-0.5 text-xs text-indigo-300 sir-tabular">
                              #{idx + 1}
                            </span>
                            <strong className="text-sm">{c.name}</strong>
                            <span className="sir-muted ml-2 text-xs">
                              {priceBandLabel(c.followers)}
                            </span>
                          </div>
                          <div className="text-right sir-tabular">
                            <div className="text-sm font-semibold">
                              {formatInr(c.amount_inr)}
                            </div>
                            <div className="sir-muted text-[11px]">
                              {c.posts} posts
                            </div>
                          </div>
                        </div>
                        <div className="mt-2 flex flex-wrap gap-3 text-xs sir-tabular">
                          <span>
                            Likely between{" "}
                            <strong>{formatViews(c.expected?.low)}</strong> and{" "}
                            <strong>{formatViews(c.expected?.high)}</strong>
                          </span>
                          <span>
                            Trust: {Math.round((c.trust ?? 0) * 100)}%
                          </span>
                          <span
                            className={
                              share > maxShare
                                ? "text-rose-300"
                                : "text-teal-300"
                            }
                          >
                            {(share * 100).toFixed(1)}% share
                          </span>
                        </div>
                      </button>
                    );
                  })}
                </div>

                {selectedCreator && (
                  <aside className="sir-card space-y-3 p-4">
                    <div className="flex items-center justify-between">
                      <div>
                        <h3 className="text-sm font-semibold">
                          {selectedCreator.name}
                        </h3>
                        <p className="sir-muted text-xs">
                          Usual: {formatViews(selectedCreator.usual_result)}
                        </p>
                      </div>
                      <span className="rounded bg-slate-800 px-2 py-0.5 text-xs text-teal-300 sir-tabular">
                        Trust {(selectedCreator.trust ?? 0).toFixed(2)}
                      </span>
                    </div>
                    <div className="space-y-1 text-xs">
                      {(selectedCreator.reasons || []).map((r) => (
                        <div key={r} className="sir-muted">
                          · {r}
                        </div>
                      ))}
                    </div>
                    {disagreementsByCreator.get(selectedCreator.creator_id) && (
                      <div className="rounded border border-amber-500/40 bg-amber-950/30 p-2.5 text-xs text-amber-200">
                        {
                          disagreementsByCreator.get(selectedCreator.creator_id)
                            .why
                        }
                      </div>
                    )}
                  </aside>
                )}
              </div>
            )}
          </section>
        )}

        {step === "why" && (
          <section className="grid gap-4 md:grid-cols-2">
            <div className="sir-card space-y-2.5 p-4">
              <h2 className="text-sm font-semibold">Rejected</h2>
              {(plan?.rejected || []).map((r) => (
                <div
                  key={r.creator_id}
                  className="rounded border border-slate-800 bg-[#0b0f1d] p-3 text-xs"
                >
                  <div className="flex justify-between">
                    <strong>{r.name}</strong>
                    <span className="text-rose-300 sir-tabular">
                      trust {r.trust}
                    </span>
                  </div>
                  <p className="sir-muted mt-1">{r.reason}</p>
                </div>
              ))}
            </div>
            <div className="sir-card space-y-3 p-4">
              <h2 className="text-sm font-semibold">
                Disagreements & What Would Change
              </h2>
              {(plan?.disagreements || []).map((d) => (
                <div
                  key={d.creator_id}
                  className="rounded border border-slate-800 bg-[#0b0f1d] p-3 text-xs"
                >
                  <div className="text-indigo-300">
                    {d.creator_id} · {d.decision}
                  </div>
                  <div className="mt-1">{d.why}</div>
                </div>
              ))}
              {(plan?.would_change_if || []).map((item) => (
                <div key={item} className="sir-muted text-xs">
                  · {item}
                </div>
              ))}
            </div>
          </section>
        )}

        {step === "chat" && (
          <section className="sir-card space-y-3 p-5">
            <h2 className="text-base font-semibold">Chat (v{plan?.version})</h2>
            {lastChanges.length > 0 && (
              <div className="rounded border border-teal-500/40 bg-teal-950/30 p-2.5 text-xs text-teal-200">
                Changes: {lastChanges.join(" · ")}
              </div>
            )}
            <div className="max-h-72 space-y-2 overflow-y-auto rounded border border-slate-800 bg-[#0b0f1d] p-3">
              {messages.map((m, i) => (
                <div key={i} className="rounded bg-slate-900 p-2.5 text-xs">
                  <strong className="mr-1.5 uppercase">{m.role}:</strong>
                  <span>{m.text}</span>
                </div>
              ))}
            </div>
            <form onSubmit={handleSendChat} className="flex gap-2">
              <input
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder="Why not Spike Creator? / Cut budget to 6 lakh"
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
              />
              <button
                type="submit"
                disabled={loading}
                className="rounded-lg bg-indigo-500 px-4 py-2 text-sm text-white"
              >
                Send
              </button>
            </form>
          </section>
        )}

        {step === "approve" && (
          <form onSubmit={handleApprove} className="sir-card space-y-4 p-5">
            <h2 className="text-base font-semibold">Approve Plan</h2>
            <p className="sir-muted text-xs">
              v{plan?.version} · {formatInr(plan?.spent_inr)} · Status:{" "}
              {plan?.status}
            </p>
            <input
              required
              value={approverName}
              onChange={(e) => setApproverName(e.target.value)}
              placeholder="Approver name"
              className="max-w-sm w-full rounded border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            />
            <button
              type="submit"
              disabled={loading || plan?.status === "approved"}
              className="rounded-lg bg-teal-500 px-4 py-2 text-sm font-medium text-slate-950 disabled:opacity-50"
            >
              {plan?.status === "approved" ? "Approved" : "Approve Plan"}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}
