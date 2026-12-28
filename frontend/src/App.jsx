import { useEffect, useMemo, useState } from "react";
import {
  approvePlanInDb,
  loadPlanFromDb,
  queryCopilotDb,
} from "./services/api";

const formatInr = (n) => `₹${Math.round(n).toLocaleString("en-IN")}`;
const formatViews = (n) =>
  n >= 1_000_000
    ? `${(n / 1_000_000).toFixed(1)}M`
    : `${Math.round(n / 1000)}k`;

export default function App() {
  const [data, setData] = useState(null);
  const [tab, setTab] = useState("plan");
  const [mode, setMode] = useState("ai");
  const [budget, setBudget] = useState(1000000);
  const [selectedId, setSelectedId] = useState("c2");
  const [drawerOpen, setDrawerOpen] = useState(true);
  const [copilotText, setCopilotText] = useState("");
  const [copilotReply, setCopilotReply] = useState(
    "Ask why a creator was rejected or test 'Cut budget to ₹6,00,000'.",
  );
  const [approval, setApproval] = useState(null);

  useEffect(() => {
    loadPlanFromDb().then((payload) => {
      setData(payload);
      setBudget(payload.brief.budgetTotal);
    });
  }, []);

  const activeRows = useMemo(() => {
    if (!data) return [];
    const source = mode === "ai" ? data.creators : data.mostFollowedBaseline;
    return source.map((c) => ({ ...c, cost: c.posts * c.ratePerPost }));
  }, [data, mode]);

  const selectedCreator = useMemo(
    () => activeRows.find((c) => c.id === selectedId) || activeRows[0] || null,
    [activeRows, selectedId],
  );

  const metrics = useMemo(() => {
    const allocated = activeRows.reduce((sum, r) => sum + r.cost, 0);
    const remaining = budget - allocated;
    const expectedViews = activeRows.reduce(
      (sum, r) => sum + r.expectedViews,
      0,
    );
    const baseViews = data?.baselineSummary?.expectedViews || 1;
    const deltaPct = Math.round(
      ((expectedViews - baseViews) / baseViews) * 100,
    );

    const megaCount = activeRows.filter((r) => r.isMega).length;
    const maxPosts = Math.max(0, ...activeRows.map((r) => r.posts));
    const maxSharePct =
      budget > 0
        ? Math.max(0, ...activeRows.map((r) => (r.cost / budget) * 100))
        : 0;

    return {
      allocated,
      remaining,
      expectedViews,
      deltaPct,
      checks: [
        {
          label: `≥ 4 YouTube Creators (${activeRows.length})`,
          ok: activeRows.length >= 4,
        },
        { label: `≤ 2 Mega 1M+ (${megaCount})`, ok: megaCount <= 2 },
        { label: `≤ 3 Posts/Creator (max ${maxPosts})`, ok: maxPosts <= 3 },
        {
          label: `≤ 35% Cap (max ${maxSharePct.toFixed(1)}%)`,
          ok: maxSharePct <= 35,
        },
      ],
    };
  }, [activeRows, budget, data]);

  if (!data) return <div className="workspace">Loading DB-backed plan…</div>;

  async function handleCopilotSubmit(e) {
    e.preventDefault();
    if (!copilotText.trim()) return;
    const res = await queryCopilotDb(
      copilotText,
      data.runMeta.planVersion,
      budget,
    );
    setCopilotReply(res.reply);
    if (res.updatedBudget) setBudget(res.updatedBudget);
    setCopilotText("");
  }

  async function handleApprove() {
    const stamp = await approvePlanInDb(data.runMeta.planVersion);
    setApproval(stamp);
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div>
          <div className="brand-title">SPEND IT RIGHT</div>
          <div className="brand-sub">LIVE2.AI · YouTube Edition</div>

          <nav className="nav-list">
            {[
              ["plan", "Spending Plan"],
              ["audit", "Agent Audit"],
              ["tradeoffs", "Tradeoffs"],
              ["methodology", "Methodology"],
            ].map(([id, label]) => (
              <button
                key={id}
                className={`nav-btn ${tab === id ? "is-active" : ""}`}
                onClick={() => setTab(id)}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>

        <div className="db-meta">
          <div className="db-status">
            <span className="dot-ok" />
            {data.datasetMeta.engine} Synced
          </div>
          <div>{data.datasetMeta.creatorsCount} YouTube channels</div>
          <div>
            {data.datasetMeta.windowLabel} · {data.datasetMeta.unseenHoldoutPct}
            % unseen holdout
          </div>
          <div>{data.datasetMeta.lastSyncLabel}</div>
        </div>
      </aside>

      <main className="workspace">
        <header className="topbar">
          <div>
            <h1 className="brief-title">{data.brief.title}</h1>
            <p className="brief-sub">
              {data.brief.goal} · Avoid: {data.brief.avoid.join(", ")}
            </p>
          </div>

          <div className="topbar-actions">
            <div className="budget-pill tabular">
              <strong>{formatInr(budget)}</strong>
              <span>
                LLM ₹{data.runMeta.llmCostInr} · {data.runMeta.latencySec}s
              </span>
            </div>
            <button className="btn" onClick={() => setDrawerOpen((v) => !v)}>
              {drawerOpen ? "Hide Inspector" : "Inspector & Co-Pilot"}
            </button>
            <button
              className={`btn btn-primary ${approval ? "is-approved" : ""}`}
              onClick={handleApprove}
            >
              {approval ? "Approved ✓" : "Approve Spending Plan"}
            </button>
          </div>
        </header>

        <section className="card">
          <div className="alloc-head tabular">
            <strong>Budget Allocation</strong>
            <span>
              Allocated: {formatInr(metrics.allocated)} · Remaining:{" "}
              {formatInr(metrics.remaining)} · Delta vs. Baseline:{" "}
              {metrics.deltaPct >= 0
                ? `+${metrics.deltaPct}%`
                : `${metrics.deltaPct}%`}{" "}
              views
            </span>
          </div>

          <div className="alloc-bar">
            {activeRows.map((r) => {
              const widthPct =
                budget > 0 ? Math.min(100, (r.cost / budget) * 100) : 0;
              return (
                <div
                  key={r.id}
                  className="alloc-seg tabular"
                  style={{ width: `${widthPct}%`, background: r.color }}
                  title={`${r.handle}: ${formatInr(r.cost)}`}
                >
                  {widthPct >= 7 ? `${widthPct.toFixed(0)}%` : ""}
                </div>
              );
            })}
          </div>

          <div className="chip-row">
            {metrics.checks.map((chk) => (
              <span
                key={chk.label}
                className={`chip ${chk.ok ? "" : "is-fail"}`}
              >
                {chk.ok ? "✓ " : "! "}
                {chk.label}
              </span>
            ))}
          </div>
        </section>

        <div className={`content-split ${drawerOpen ? "" : "no-drawer"}`}>
          <section className="card">
            {tab === "plan" && (
              <>
                <div className="table-toolbar">
                  <strong>Spending Plan ({data.datasetMeta.platform})</strong>
                  <div className="segmented">
                    <button
                      className={mode === "ai" ? "is-active" : ""}
                      onClick={() => setMode("ai")}
                    >
                      AI Optimized Plan
                    </button>
                    <button
                      className={mode === "baseline" ? "is-active" : ""}
                      onClick={() => setMode("baseline")}
                    >
                      Most-Followed Baseline
                    </button>
                  </div>
                </div>

                <table className="creator-table tabular">
                  <thead>
                    <tr>
                      <th>Creator & Tier</th>
                      <th>Posts & Rate</th>
                      <th>Cost</th>
                      <th>Expected Views (80% Range)</th>
                      <th>Auditor Fit</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeRows.map((row) => {
                      const span = Math.max(1, row.rangeHigh - row.rangeLow);
                      const leftPct = Math.max(
                        0,
                        Math.min(
                          85,
                          ((row.expectedViews - row.rangeLow) / span) * 100,
                        ),
                      );
                      return (
                        <tr
                          key={row.id}
                          className={
                            selectedCreator?.id === row.id ? "is-selected" : ""
                          }
                          onClick={() => {
                            setSelectedId(row.id);
                            setDrawerOpen(true);
                          }}
                        >
                          <td>
                            <div className="creator-cell">
                              <img
                                className="avatar"
                                src={row.avatar}
                                alt={row.handle}
                              />
                              <div>
                                <div>
                                  <strong>{row.handle}</strong>
                                  {row.unseenCreator ? " · Unseen" : ""}
                                </div>
                                <div className="brief-sub">
                                  {row.tier} · {row.subscribers} subs
                                </div>
                              </div>
                            </div>
                          </td>
                          <td>
                            {row.posts} × {formatInr(row.ratePerPost)}
                          </td>
                          <td>
                            <strong>{formatInr(row.cost)}</strong>
                          </td>
                          <td>
                            <div>{formatViews(row.expectedViews)} views</div>
                            <div className="range-track">
                              <div
                                className="range-fill"
                                style={{ left: "8%", width: "84%" }}
                              />
                              <div
                                className="range-dot"
                                style={{ left: `${leftPct}%` }}
                              />
                            </div>
                            <div className="brief-sub">
                              {formatViews(row.rangeLow)}–
                              {formatViews(row.rangeHigh)}
                            </div>
                          </td>
                          <td>
                            <span
                              className={`badge ${
                                row.status === "On Brief"
                                  ? ""
                                  : row.status === "Topic Shift"
                                    ? "badge-warn"
                                    : "badge-alert"
                              }`}
                            >
                              {row.status} {row.auditorFit}%
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </>
            )}

            {tab === "audit" && (
              <div className="stack-list">
                <strong>Three-Agent Disagreement Log</strong>
                {data.disagreements.map((d) => (
                  <div key={d.id} className="video-tile">
                    <strong>
                      {d.creator} · {d.favoredBy} vs. {d.flaggedBy}
                    </strong>
                    <p>{d.conflict}</p>
                    <p>
                      <strong>Resolution:</strong> {d.resolution}
                    </p>
                  </div>
                ))}
              </div>
            )}

            {tab === "tradeoffs" && (
              <div className="stack-list">
                <strong>Rejected Strong Candidates</strong>
                {data.rejectedCandidates.map((r) => (
                  <div key={r.id} className="video-tile">
                    <strong>
                      {r.handle} ({r.tier}) · {r.code}
                    </strong>
                    <p>{r.reason}</p>
                  </div>
                ))}
                <strong>What Would Change This Plan</strong>
                {data.scenarios.map((s) => (
                  <div key={s} className="video-tile">
                    {s}
                  </div>
                ))}
              </div>
            )}

            {tab === "methodology" && (
              <div className="stack-list">
                <strong>Dataset & Evaluation Contract</strong>
                <div className="video-tile">
                  Splits: {data.datasetMeta.splitDates}
                </div>
                <div className="video-tile">
                  Sources & Gaps: {data.datasetMeta.sources}
                </div>
                <div className="video-tile">
                  Model Stack: {data.runMeta.modelStack}
                </div>
              </div>
            )}
          </section>

          {drawerOpen && selectedCreator && (
            <aside className="card drawer">
              <div className="drawer-head">
                <div className="creator-cell">
                  <img
                    className="avatar"
                    src={selectedCreator.avatar}
                    alt={selectedCreator.handle}
                  />
                  <div>
                    <strong>{selectedCreator.handle}</strong>
                    <div className="brief-sub">
                      {selectedCreator.tier} · {selectedCreator.subscribers}{" "}
                      subs
                    </div>
                  </div>
                </div>
                <button className="btn" onClick={() => setDrawerOpen(false)}>
                  ×
                </button>
              </div>

              <div className="audit-stamp">
                <strong>Rate Card Math:</strong> {selectedCreator.posts} ×{" "}
                {formatInr(selectedCreator.ratePerPost)} ={" "}
                {formatInr(selectedCreator.cost)}
              </div>

              <div className="audit-stamp">
                <div>
                  <strong>Trend Scout:</strong>{" "}
                  {selectedCreator.agents.trendScout}
                </div>
                <div>
                  <strong>Influencer Intel:</strong>{" "}
                  {selectedCreator.agents.influencerIntel}
                </div>
                <div>
                  <strong>Campaign Auditor:</strong>{" "}
                  {selectedCreator.agents.campaignAuditor}
                </div>
              </div>

              {selectedCreator.recentVideos?.length > 0 && (
                <div className="audit-stamp">
                  <strong>Recent YouTube Videos</strong>
                  <div className="video-grid">
                    {selectedCreator.recentVideos.map((v) => (
                      <div key={v.title} className="video-tile">
                        <strong>{v.title}</strong>
                        <div className="brief-sub">{v.views}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <form className="copilot-box" onSubmit={handleCopilotSubmit}>
                <strong>Manager Co-Pilot</strong>
                <div className="brief-sub">{copilotReply}</div>
                <input
                  className="copilot-input"
                  value={copilotText}
                  onChange={(e) => setCopilotText(e.target.value)}
                  placeholder="Cut budget to ₹6,00,000 or ask why..."
                />
                <button className="btn btn-primary" type="submit">
                  Update Plan
                </button>
              </form>

              <div className="audit-stamp">
                {approval
                  ? `Approved by ${approval.approvedBy} at ${approval.approvedAt} · ${data.runMeta.planVersion}`
                  : `DB Verified · Audit ID ${data.runMeta.planVersion}`}
              </div>
            </aside>
          )}
        </div>
      </main>
    </div>
  );
}
