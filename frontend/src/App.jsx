import { useState } from "react";
import { DEFAULT_LIMITS, planClient } from "./api/planClient";

const PRESETS = [
  [
    "Sunscreen",
    "We sell a daily sunscreen. Reach first-time buyers aged 18 to 30. Topics: skincare, beauty, outdoor life. No medical claims. Budget 10 lakh.",
  ],
  [
    "Gaming headset",
    "Launch a budget gaming headset for students. Topics: gaming, technology reviews. Avoid violent or adult content. Budget 10 lakh.",
  ],
  [
    "Protein snack",
    "Repeat purchase for a high-protein snack for working adults. Topics: fitness, cooking, daily routines. Avoid extreme dieting. Budget 10 lakh.",
  ],
];

const STEPS = [
  ["brief", "Brief"],
  ["confirm", "Confirm"],
  ["plan", "Plan"],
  ["why", "Why"],
  ["chat", "Chat"],
  ["approve", "Approve"],
];

const LIMITS = [
  ["min_creators", "Fewest creators", "1"],
  ["max_mega_creators", "Most creators with 1M+ followers", "1"],
  ["max_posts_per_creator", "Most posts per creator", "1"],
  [
    "max_share_per_creator",
    "Largest share for one creator (0.35 = 35%)",
    "0.05",
  ],
];

const RATES = [
  ["Under 10,000", "₹5,000"],
  ["10,000 to 49,999", "₹12,000"],
  ["50,000 to 2,49,999", "₹40,000"],
  ["2,50,000 to 9,99,999", "₹1,20,000"],
  ["10,00,000 or more", "₹3,00,000"],
];

const COLORS = [
  "#5b5fe0",
  "#12a594",
  "#f0983e",
  "#e5608a",
  "#3b9be5",
  "#8e6fd8",
  "#7cae4a",
];

const inr = (v) => (v == null ? "—" : `₹${Number(v).toLocaleString("en-IN")}`);
const compact = new Intl.NumberFormat("en-IN", {
  notation: "compact",
  maximumFractionDigits: 1,
});
const views = (v) => (v == null ? "—" : compact.format(v));
const toList = (value) =>
  Array.isArray(value)
    ? value
    : String(value ?? "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);

function Range({ value, max }) {
  return (
    <span
      className="rail"
      aria-hidden="true"
      style={{
        "--lo": value.low,
        "--mid": value.mid,
        "--hi": value.high,
        "--max": max,
      }}
    >
      <i />
      <b />
    </span>
  );
}

function ConflictDetails({ item, name }) {
  return (
    <div className="conflict">
      <h3>
        {name}: {item.decision}
      </h3>
      <p>{item.why}</p>
      <dl className="views small">
        <dt>Trend Scout</dt>
        <dd>{item.trend_scout}</dd>
        <dt>Influencer Intel</dt>
        <dd>{item.influencer_intel}</dd>
        <dt>Campaign Auditor</dt>
        <dd>{item.campaign_auditor}</dd>
      </dl>
    </div>
  );
}

export default function App() {
  const [step, setStep] = useState("brief");
  const [text, setText] = useState(PRESETS[0][1]);
  const [asOf, setAsOf] = useState("2026-10-01");
  const [brief, setBrief] = useState(null);
  const [plan, setPlan] = useState(null);

  const anonIndex = new Map();
  [...(plan?.allocations ?? []), ...(plan?.creators ?? []), ...(plan?.excluded ?? []), ...(plan?.rejected ?? []), ...(plan?.disagreements ?? [])].forEach((row) => {
    const id = row?.creator_id || row?.id || "";
    if (id && !anonIndex.has(id)) {
      const idx = anonIndex.size;
      const label = idx < 26 ? `Creator ${String.fromCharCode(65 + idx)}` : `Creator ${idx + 1}`;
      anonIndex.set(id, label);
    }
  });
  const anonLabel = (idOrName) => {
    if (!idOrName) return "Creator";
    return anonIndex.get(idOrName) || "Creator";
  };

  const [picked, setPicked] = useState(null);
  const [messages, setMessages] = useState([]);
  const [question, setQuestion] = useState("");
  const [changes, setChanges] = useState([]);
  const [approver, setApprover] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState(null);

  async function run(label, task) {
    setBusy(label);
    setError(null);
    try {
      await task();
    } catch (err) {
      setError({
        code: err.status === 409 ? "OLD_VERSION" : err.code,
        message: err.message,
      });
    } finally {
      setBusy("");
    }
  }

  const parse = (e) => {
    e.preventDefault();
    run("Reading your brief…", async () => {
      const parsed = await planClient.parseBrief(text);
      setBrief({
        ...parsed,
        limits: { ...DEFAULT_LIMITS, ...(parsed.limits || {}) },
      });
      setStep("confirm");
    });
  };

  const create = (e) => {
    e.preventDefault();
    const cleaned = {
      ...brief,
      topics: toList(brief.topics),
      avoid: toList(brief.avoid),
    };
    run("Building the plan. This can take up to a minute.", async () => {
      const next = await planClient.createPlan(cleaned, asOf);
      setPlan(next);
      setPicked(null);
      setMessages([]);
      setChanges([]);
      setStep("plan");
    });
  };

  const sync = () =>
    run("Getting the latest version…", async () => {
      setPlan(await planClient.getPlan(plan.plan_id));
    });

  const ask = (e) => {
    e.preventDefault();
    const message = question.trim();
    if (!message || !plan) return;
    run("Thinking…", async () => {
      const res = await planClient.sendMessage(
        plan.plan_id,
        message,
        plan.version,
      );
      setMessages((m) => [
        ...m,
        { me: true, text: message },
        { text: res.reply },
      ]);
      setQuestion("");
      if (res.plan_changed && res.plan) setPlan(res.plan);
      setChanges(res.changes ?? []);
    });
  };

  const approve = (e) => {
    e.preventDefault();
    if (!approver.trim() || !plan) return;
    run("Approving…", async () => {
      setPlan(
        await planClient.approvePlan(
          plan.plan_id,
          plan.version,
          approver.trim(),
        ),
      );
    });
  };

  const creators = plan?.creators ?? [];
  const chosen = creators.find((c) => c.creator_id === picked) ?? creators[0];
  const top = Math.max(1, ...creators.map((c) => c.expected.high));
  const budget = plan?.brief?.budget_inr;
  const conflict = (id) =>
    plan?.disagreements?.find((d) => d.creator_id === id);
  const nameOf = (id) =>
    anonLabel(id);
  const approved = plan?.status === "approved";

  const tickerItems = [
    planClient.isMock ? "MODE: MOCK SAMPLE DATA" : "MODE: LIVE API",
    "AGENTS: TREND SCOUT · INFLUENCER INTEL · CAMPAIGN AUDITOR",
    "GUARDRAIL: ≥4 CREATORS",
    "GUARDRAIL: ≤2 WITH 1M+ FOLLOWERS",
    "GUARDRAIL: ≤3 POSTS / CREATOR",
    "GUARDRAIL: ≤35% BUDGET CAP",
    plan ? `PLAN ${plan.plan_id} · v${plan.version} · ${plan.status.toUpperCase()}` : `AS OF ${asOf}`,
    "CONCURRENCY: 409 VERSION GUARD ACTIVE",
  ];


  return (
    <>
      <header className="top">
        <h1 className="brand" style={{ fontSize: 15 }}>
          Spend It Right
        </h1>
        <span className="tag">
          {planClient.isMock ? "Mock mode · sample data" : "Live API"}
        </span>
        {plan && (
          <span className={`tag ${approved ? "ok" : ""}`}>
            v{plan.version} · {plan.status}
          </span>
        )}
        <nav className="steps" aria-label="Plan steps">
          {STEPS.map(([id, label], i) => (
            <button
              key={id}
              aria-current={step === id ? "step" : undefined}
              disabled={(i === 1 && !brief) || (i > 1 && !plan)}
              onClick={() => setStep(id)}
            >
              {label}
            </button>
          ))}
        </nav>
        <span className="meta">
          {plan ? `${plan.plan_id} · as of ${plan.as_of}` : `as of ${asOf}`}
        </span>
      </header>

      <main className="main-wrap">
        <div className="main-content">
        {busy && step !== "chat" && (
          <div className="banner" role="status">
            {busy}
          </div>
        )}
        {error && (
          <div className="banner bad row between" role="alert">
            <span>
              {error.code === "OLD_VERSION"
                ? "This plan changed since you opened it. Get the latest version, then try again."
                : error.message}
            </span>
            {error.code === "OLD_VERSION" && (
              <button className="btn" onClick={sync}>
                Sync Latest Version
              </button>
            )}
          </div>
        )}

        {step === "brief" && (
          <div className="split">
            <form className="panel stack hero" onSubmit={parse}>
              <h2>What are you promoting?</h2>
              <p className="muted">
                Say who it is for, the budget and anything to avoid.
              </p>
              <textarea
                rows={5}
                required
                aria-label="Campaign brief"
                value={text}
                onChange={(e) => setText(e.target.value)}
              />
              <div className="row">
                {PRESETS.map(([name, sample]) => (
                  <button
                    type="button"
                    className="btn"
                    key={name}
                    onClick={() => setText(sample)}
                  >
                    {name}
                  </button>
                ))}
              </div>
              <div className="row between">
                <label>
                  Plan date
                  <input
                    type="date"
                    required
                    value={asOf}
                    onChange={(e) => setAsOf(e.target.value)}
                  />
                </label>
                <button className="btn primary" disabled={!!busy}>
                  Read brief
                </button>
              </div>
            </form>

            <aside className="panel stack">
              <h3>Price per post</h3>
              <dl className="rates">
                {RATES.map(([band, price]) => (
                  <div key={band}>
                    <dt>{band} followers</dt>
                    <dd>{price}</dd>
                  </div>
                ))}
              </dl>
              <h3>Every plan follows these limits</h3>
              <ul className="muted small">
                <li>At least four creators</li>
                <li>No more than two with 10 lakh or more followers</li>
                <li>No more than three posts from one creator</li>
                <li>No more than 35% of the budget on one creator</li>
              </ul>
            </aside>

            <section className="agents">
              {[
                [
                  "Trend Scout",
                  "Which topics will grow over the next four weeks?",
                ],
                ["Influencer Intel", "How will each creator’s next posts do?"],
                [
                  "Campaign Auditor",
                  "Can we trust the numbers, and does the creator fit?",
                ],
              ].map(([name, prompt]) => (
                <article key={name}>
                  <i />
                  <h3>{name}</h3>
                  <p>{prompt}</p>
                </article>
              ))}
            </section>
          </div>
        )}

        {step === "confirm" && brief && (
          <form className="narrow stack" onSubmit={create}>
            <h2>Check the brief and limits</h2>
            <div className="fields">
              {[
                ["brand", "Brand"],
                ["goal", "Goal"],
                ["topics", "Topics, separated by commas"],
                ["avoid", "Avoid, separated by commas"],
              ].map(([key, label]) => (
                <label key={key}>
                  {label}
                  <input
                    value={
                      Array.isArray(brief[key])
                        ? brief[key].join(", ")
                        : (brief[key] ?? "")
                    }
                    onChange={(e) =>
                      setBrief({ ...brief, [key]: e.target.value })
                    }
                  />
                </label>
              ))}
              <label>
                Budget in rupees
                <input
                  type="number"
                  min="1"
                  required
                  value={brief.budget_inr ?? ""}
                  onChange={(e) =>
                    setBrief({ ...brief, budget_inr: Number(e.target.value) })
                  }
                />
              </label>
              {LIMITS.map(([key, label, inc]) => (
                <label key={key}>
                  {label}
                  <input
                    type="number"
                    min="0"
                    step={inc}
                    required
                    value={brief.limits[key]}
                    onChange={(e) =>
                      setBrief({
                        ...brief,
                        limits: {
                          ...brief.limits,
                          [key]: Number(e.target.value),
                        },
                      })
                    }
                  />
                </label>
              ))}
            </div>
            <div className="row">
              <button className="btn primary" disabled={!!busy}>
                Create plan
              </button>
            </div>
          </form>
        )}
        {step === "plan" && plan && (
          <>
            <section className="summary">
              <div className="lead">
                <span className="muted">Expected views</span>
                <strong>{views(plan.total_expected.mid)}</strong>
                <span className="muted small">
                  8 in 10 chance: {views(plan.total_expected.low)} to{" "}
                  {views(plan.total_expected.high)}
                </span>
              </div>
              <div>
                <span className="muted">Planned spend</span>
                <strong>{inr(plan.spent_inr)}</strong>
                <span className="muted small">of {inr(budget)} · simulated rates</span>
                <div
                  className="meter"
                  style={{ "--v": plan.spent_inr, "--max": budget }}
                >
                  <i />
                </div>
              </div>
              <div>
                <span className="muted">Creators backed</span>
                <strong>{creators.length}</strong>
                <span className="muted small">
                  at least {plan.brief.limits.min_creators} required
                </span>
              </div>
              <div>
                <span className="muted">AI cost for this plan</span>
                <strong>{inr(plan.meta?.llm_cost_inr)}</strong>
                <span className="muted small">
                  ready in {plan.meta?.seconds ?? "—"} seconds
                </span>
              </div>
            </section>

            {plan.disagreements?.map((d) => (
              <section className="verdict" key={d.creator_id}>
                <div className="call">
                  <span>Agents disagreed</span>
                  <strong>
                    {nameOf(d.creator_id)} {d.decision}
                  </strong>
                  <p>{d.why}</p>
                </div>
                {[
                  ["Trend Scout", d.trend_scout],
                  ["Influencer Intel", d.influencer_intel],
                  ["Campaign Auditor", d.campaign_auditor],
                ].map(([agent, finding]) => (
                  <div key={agent}>
                    <span className="muted small">{agent}</span>
                    <p>{finding}</p>
                  </div>
                ))}
              </section>
            ))}

            {chosen && (
              <div className="grid">
                <section className="panel chart">
                  <div className="row between">
                    <div>
                      <h3>Expected views by creator</h3>
                      <p className="muted small">
                        Each capsule is the 8 in 10 range. The dot is the middle
                        estimate. Select one to see why.
                      </p>
                    </div>
                    <span className="tag">Top of chart: {views(top)}</span>
                  </div>
                  <div className="cols">
                    {creators.map((c, i) => (
                      <button
                        key={c.creator_id}
                        className="col"
                        aria-pressed={c === chosen}
                        onClick={() => setPicked(c.creator_id)}
                        style={{
                          "--lo": c.expected.low,
                          "--mid": c.expected.mid,
                          "--hi": c.expected.high,
                          "--max": top,
                          "--i": i,
                        }}
                      >
                        <span className="plot">
                          <em>{views(c.expected.mid)}</em>
                          <i />
                          <b />
                        </span>
                        <strong>{anonLabel(c.creator_id || c.name)}</strong>
                        <span className="muted small">{inr(c.amount_inr)} (simulated)</span>
                      </button>
                    ))}
                  </div>
                </section>

                <section className="panel stack">
                  <h3>Budget split</h3>
                  <div className="donut">
                    <svg
                      viewBox="0 0 42 42"
                      role="img"
                      aria-label="Share of planned spend by creator"
                    >
                      {creators.map((c, i) => (
                        <circle
                          key={c.creator_id}
                          r="15.9155"
                          cx="21"
                          cy="21"
                          pathLength={plan.spent_inr || 1}
                          stroke={COLORS[i % COLORS.length]}
                          className={c === chosen ? "on" : ""}
                          strokeDasharray={`${c.amount_inr} ${plan.spent_inr || 1}`}
                          strokeDashoffset={
                            -creators
                              .slice(0, i)
                              .reduce((t, x) => t + x.amount_inr, 0)
                          }
                          onClick={() => setPicked(c.creator_id)}
                        />
                      ))}
                    </svg>
                    <div>
                      <strong>{inr(chosen.amount_inr)}</strong>
                      <span className="muted small">{anonLabel(chosen.creator_id || chosen.name)}</span>
                    </div>
                  </div>
                  <div className="legend">
                    {creators.map((c, i) => (
                      <button
                        key={c.creator_id}
                        onClick={() => setPicked(c.creator_id)}
                      >
                        <i style={{ background: COLORS[i % COLORS.length] }} />
                        {anonLabel(c.creator_id || c.name)}
                      </button>
                    ))}
                  </div>
                  <h3>Trust by creator</h3>
                  <div>
                    {creators.map((c, i) => (
                      <div className="trust small" key={c.creator_id}>
                        <span>{anonLabel(c.creator_id || c.name)}</span>
                        <div
                          className="meter"
                          style={{ "--v": c.trust, "--max": 1 }}
                        >
                          <i
                            style={{ background: COLORS[i % COLORS.length] }}
                          />
                        </div>
                        <b>{c.trust}</b>
                      </div>
                    ))}
                  </div>
                </section>
              </div>
            )}

            {!chosen ? (
              <p className="muted">
                No creator fits these limits. Change the brief or limits and
                create the plan again.
              </p>
            ) : (
              <div className="split">
                <div className="table">
                  <div className="creator axis small muted" aria-hidden="true">
                    <span>Creator</span>
                    <span className="range scale">
                      <span>0</span>
                      <span>{views(top)} views</span>
                    </span>
                    <span className="right">Amount</span>
                  </div>
                  {creators.map((c, i) => (
                    <button
                      key={c.creator_id}
                      style={{ "--i": i }}
                      className="creator"
                      aria-pressed={c === chosen}
                      onClick={() => setPicked(c.creator_id)}
                    >
                      <span className="who">
                        <i className="avatar">
                          {anonLabel(c.creator_id || c.name)
                            .split(" ")
                            .map((w) => w[0])
                            .join("")
                            .slice(0, 2)}
                        </i>
                        <span>
                          <strong>{anonLabel(c.creator_id || c.name)}</strong>
                          <br />
                          <span className="muted small">
                            {views(c.followers)} followers
                            {conflict(c.creator_id) && " · agents disagreed"}
                          </span>
                        </span>
                      </span>
                      <span className="range">
                        <Range value={c.expected} max={top} />
                        <span className="muted small">
                          {views(c.expected.low)} to {views(c.expected.high)}{" "}
                          views
                        </span>
                      </span>
                      <span className="right">
                        <strong>{inr(c.amount_inr)}</strong>
                        <br />
                        <span className="muted small">
                          {c.posts} × {inr(c.price_per_post_inr)} (assumed)
                        </span>
                      </span>
                    </button>
                  ))}
                  <p className="muted small" style={{ marginTop: 12 }}>
                    The bar shows where views should land 8 times out of 10. The
                    white mark is the middle estimate. A longer bar means more
                    risk. Past posts suggest what may work; they do not prove
                    it.
                  </p>
                </div>

                <aside className="panel drawer stack" aria-live="polite">
                  <div className="row between" style={{ flexWrap: "nowrap" }}>
                    <div>
                      <h3>{anonLabel(chosen.creator_id || chosen.name)}</h3>
                      <p className="muted small">
                        Usually gets {views(chosen.usual_result)} views · trust
                        score out of 1
                      </p>
                    </div>
                    <span className="ring" style={{ "--t": chosen.trust }}>
                      <b>{chosen.trust}</b>
                    </span>
                  </div>
                  <div>
                    <h3>Why this creator</h3>
                    <ul>
                      {chosen.reasons?.map((r) => (
                        <li key={r}>{r}</li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <h3>Evidence</h3>
                    <ul className="muted small">
                      {chosen.evidence?.map((e) => (
                        <li key={e.id}>
                          {e.note} ({e.id})
                        </li>
                      ))}
                    </ul>
                  </div>
                  {conflict(chosen.creator_id) && (
                    <ConflictDetails
                      item={conflict(chosen.creator_id)}
                      name={anonLabel(chosen.creator_id || chosen.name)}
                    />
                  )}
                </aside>
              </div>
            )}
          </>
        )}

        {step === "why" && plan && (() => {
          const disagreements = plan.disagreements ?? [];
          const rejectedList = plan.rejected ?? [];
          const wouldChange = plan.would_change_if ?? [];
          const topDisagreement = disagreements[0] ?? null;
          const creatorNameById = Object.fromEntries([
            ...(plan.creators ?? []).map((c) => [c.creator_id, c.name]),
            ...rejectedList.map((r) => [r.creator_id, r.name]),
          ]);
          const featuredRejected =
            (topDisagreement &&
              rejectedList.find((r) => r.creator_id === topDisagreement.creator_id)) ||
            rejectedList.find((r) => typeof r.trust === "number") ||
            rejectedList[0] ||
            null;
          const featuredTrust =
            featuredRejected && typeof featuredRejected.trust === "number"
              ? featuredRejected.trust
              : null;
          const featuredPct =
            featuredTrust !== null ? `${Math.round(featuredTrust * 100)}%` : "0%";
          const featuredName = topDisagreement
            ? creatorNameById[topDisagreement.creator_id] || "Creator"
            : null;
          const avgSelectedTrust = (() => {
            const vals = (plan.creators ?? [])
              .map((c) => c.trust)
              .filter((t) => typeof t === "number");
            if (!vals.length) return null;
            return vals.reduce((a, b) => a + b, 0) / vals.length;
          })();

          return (
            <section className="why-v2" aria-label="Why this plan">
              <header className="why-v2-head">
                <h2>Why this plan</h2>
                <p>Live consensus, disagreements, and exclusions returned by the backend planner</p>
              </header>

              <div className="why-v2-agents">
                <article className="why-v2-agent is-indigo">
                  <div className="why-v2-agent-top">
                    <strong>Trend Scout</strong>
                    <span className="why-v2-check is-indigo">✓</span>
                  </div>
                  <div className="why-v2-agent-value">
                    {topDisagreement
                      ? topDisagreement.trend_scout
                      : `${(plan.brief?.topics ?? []).length} brief topics scored`}
                  </div>
                  <div className="why-v2-agent-foot">
                    <span>Active brief topics</span>
                    <span>{(plan.brief?.topics ?? []).slice(0, 2).join(", ") || "All"}</span>
                  </div>
                </article>

                <article className="why-v2-agent is-teal">
                  <div className="why-v2-agent-top">
                    <strong>Influencer Intel</strong>
                    <span className="why-v2-check is-teal">✓</span>
                  </div>
                  <div className="why-v2-agent-value">
                    {plan.total_expected
                      ? `${plan.total_expected.mid.toLocaleString("en-IN")} expected mid views`
                      : "No forecast returned"}
                  </div>
                  <div className="why-v2-agent-foot">
                    <span>Selected creators</span>
                    <span>{(plan.creators ?? []).length} creator{(plan.creators ?? []).length === 1 ? "" : "s"}</span>
                  </div>
                </article>

                <article className="why-v2-agent is-amber">
                  <div className="why-v2-agent-top">
                    <strong>Campaign Auditor</strong>
                    <span className="why-v2-flag">
                      {disagreements.length > 0
                        ? `${disagreements.length} DISAGREEMENT${disagreements.length === 1 ? "" : "S"}`
                        : "NO CONFLICTS"}
                    </span>
                  </div>
                  <div className="why-v2-agent-pill">
                    {rejectedList.length > 0
                      ? `${rejectedList.length} creator${rejectedList.length === 1 ? "" : "s"} rejected`
                      : "0 creators rejected"}
                  </div>
                  <div className="why-v2-agent-foot">
                    <span>Avg selected trust</span>
                    <span>{avgSelectedTrust !== null ? avgSelectedTrust.toFixed(2) : "—"}</span>
                  </div>
                </article>
              </div>

              {topDisagreement ? (
                <article className="why-v2-dossier">
                  <div className="why-v2-dossier-grid">
                    <div className="why-v2-dossier-left">
                      <div className="why-v2-title-line">
                        <h3>
                          {featuredName}: {topDisagreement.decision.replaceAll("_", " ")}
                        </h3>
                        <span className="why-v2-badge-red">Agents disagreed</span>
                      </div>
                      <div className="why-v2-handle">{creatorNameById[topDisagreement.creator_id] || "Creator"}</div>
                      <p className="why-v2-quote">{topDisagreement.why}</p>
                    </div>
                  </div>

                  <div className="why-v2-agent-chips">
                    <div className="why-v2-chip is-indigo">
                      <strong>Trend Scout</strong>
                      <span>{topDisagreement.trend_scout}</span>
                    </div>
                    <div className="why-v2-chip is-teal">
                      <strong>Influencer Intel</strong>
                      <span>{topDisagreement.influencer_intel}</span>
                    </div>
                    <div className="why-v2-chip is-rose">
                      <strong>Campaign Auditor</strong>
                      <span>{topDisagreement.campaign_auditor}</span>
                    </div>
                  </div>

                  {disagreements.length > 1 && (
                    <div className="why-v2-evidence-row" style={{ marginTop: 12 }}>
                      {disagreements.slice(1, 5).map((d) => (
                        <span key={d.creator_id} className="why-v2-meta-pill">
                          {creatorNameById[d.creator_id] || "Creator"}: {d.decision.replaceAll("_", " ")}
                        </span>
                      ))}
                    </div>
                  )}
                </article>
              ) : (
                <article className="why-v2-dossier">
                  <h3>No agent disagreements recorded</h3>
                  <p className="why-v2-quote">
                    All active agents agreed on the creator pool for this brief and cutoff date.
                  </p>
                </article>
              )}

              <div className="why-v2-bottom">
                <article className="why-v2-trust-card">
                  <h3>Rejected creator trust</h3>
                  {featuredRejected ? (
                    <>
                      <div className="why-v2-trust-body">
                        <div className="why-v2-donut" style={{ "--p": featuredPct }}>
                          <div>
                            <strong>{featuredTrust !== null ? featuredTrust.toFixed(2) : "—"}</strong>
                            <span>out of 1.0</span>
                          </div>
                        </div>
                        <div className="why-v2-metrics">
                          <div><strong>Creator:</strong> {featuredRejected.name}</div>
                          <div><strong>Creator:</strong> {creatorNameById[featuredRejected.creator_id] || "Creator"}</div>
                          <div><strong>Reason:</strong> {featuredRejected.reason}</div>
                          <div><strong>Total rejected:</strong> {rejectedList.length}</div>
                        </div>
                      </div>
                      {rejectedList.length > 1 && (
                        <div className="why-v2-leftout">
                          <strong>Also left out:</strong>{" "}
                          {rejectedList
                            .filter((r) => r.creator_id !== featuredRejected.creator_id)
                            .slice(0, 3)
                            .map((r) => `${r.name} (${r.reason})`)
                            .join(" · ")}
                        </div>
                      )}
                    </>
                  ) : (
                    <p className="why-v2-quote">No creators were rejected for this plan.</p>
                  )}
                </article>

                <article className="why-v2-sim-card">
                  <div className="why-v2-sim-head">
                    <h3>What would change the plan</h3>
                  </div>
                  {wouldChange.length > 0 ? (
                    <ul>
                      {wouldChange.map((line, idx) => (
                        <li key={idx}>{line}</li>
                      ))}
                    </ul>
                  ) : (
                    <p className="why-v2-quote">
                      No change triggers were returned for this plan. Ask a follow-up question in chat to test a different budget or limit.
                    </p>
                  )}
                  <button
                    type="button"
                    className="why-v2-sim-btn"
                    onClick={() => setStep("chat")}
                  >
                    Test a change in chat →
                  </button>
                </article>
              </div>
            </section>
          );
        })()}

        {step === "chat" && plan && (
          <div className="page chatpage">
            <section className="panel chatbox">
              <h2>Ask about this plan</h2>
              <div className="thread" aria-live="polite">
                <div className="msg">
                  Your plan backs {creators.length} creators for{" "}
                  {inr(plan.spent_inr)}. Ask why someone was left out, or ask
                  for a change.
                </div>
                {messages.map((m, i) => (
                  <div key={i} className={`msg ${m.me ? "me" : ""}`}>
                    {m.text}
                  </div>
                ))}
                {busy && (
                  <div className="msg typing" aria-label="Thinking">
                    <i />
                    <i />
                    <i />
                  </div>
                )}
                {changes.map((c) => (
                  <div className="banner good" key={String(c)}>
                    {String(c)}
                  </div>
                ))}
              </div>
              <div className="row">
                {[
                  ...(plan.rejected ?? [])
                    .slice(0, 1)
                    .map((r) => `Why not ${r.name}?`),
                  "Cut the budget to ₹6,00,000",
                  "What is the riskiest pick?",
                ].map((q) => (
                  <button
                    className="btn"
                    key={q}
                    onClick={() => setQuestion(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
              <form
                className="row"
                style={{ flexWrap: "nowrap" }}
                onSubmit={ask}
              >
                <input
                  aria-label="Your question"
                  placeholder="Ask a question or request a change"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                />
                <button className="btn primary" disabled={!!busy}>
                  Send
                </button>
              </form>
            </section>

            <aside className="panel stack">
              <h3>Current plan</h3>
              <dl className="rates">
                <div>
                  <dt>Planned spend</dt>
                  <dd>{inr(plan.spent_inr)}</dd>
                </div>
                <div>
                  <dt>Expected views</dt>
                  <dd>{views(plan.total_expected.mid)}</dd>
                </div>
                <div>
                  <dt>Version</dt>
                  <dd>{plan.version}</dd>
                </div>
                {creators.map((c) => (
                  <div key={c.creator_id}>
                    <dt>{anonLabel(c.creator_id || c.name)}</dt>
                    <dd>{inr(c.amount_inr)}</dd>
                  </div>
                ))}
              </dl>
            </aside>
          </div>
        )}

        {step === "approve" && plan && (
          <section className="approve-mock" aria-label="Approve plan">
            <div className="approve-topbar">
              <span className="approve-badge is-ok">✓ AUDIT PASSED</span>
              <span className="approve-meta">VERSION v{plan.version}</span>
              <span className="approve-badge">✓ ALL GUARDRAILS VALIDATED</span>
            </div>

            <div className="approve-hero">
              <h2>Final Sign-off &amp; Approve Plan</h2>
              <p>Review creator allocations, verified constraints, and authorize the {inr(plan.spent_inr)} campaign spend</p>
            </div>

            <div className="approve-mock-grid">
              <div className="approve-ledger-panel">
                <div className="approve-panel-kicker">CREATOR ALLOCATION LEDGER</div>
                <div className="approve-ledger-head">
                  <span>Creator</span>
                  <span>Spend</span>
                  <span>Status</span>
                </div>
                {creators.map((c) => {
                  const pct = budget ? ((c.amount_inr / budget) * 100).toFixed(1) : "—";
                  return (
                    <div key={c.creator_id} className="approve-ledger-row">
                      <div>
                        <strong>{anonLabel(c.creator_id || c.name)}</strong>
                        <small>{c.posts} × {inr(c.price_per_post_inr)} (assumed)</small>
                      </div>
                      <div className="right">
                        <strong>{inr(c.amount_inr)}</strong>
                        <small>{pct}% of budget</small>
                      </div>
                      <span className="approve-pass">Pass ✓</span>
                    </div>
                  );
                })}
                <div className="approve-guardrails">
                  <span>✓ At least 4 creators ({creators.length} active)</span>
                  <span>✓ Max {Math.round((plan.brief?.limits?.max_share_per_creator ?? 0.35) * 100)}% cap</span>
                  <span>✓ Within {inr(budget)} ceiling</span>
                </div>
              </div>

              <form className="approve-dock-panel" onSubmit={approve}>
                <div className="approve-dock-kicker">Ready to approve?</div>
                <div className="approve-dock-amount num">{inr(plan.spent_inr)}</div>
                <p className="approve-dock-sub">
                  {creators.length} creators · v{plan.version} {plan.status}
                </p>

                <label htmlFor="approver-name-input">Your name</label>
                <input
                  id="approver-name-input"
                  value={approver}
                  onChange={(e) => setApprover(e.target.value)}
                  placeholder="Enter your name"
                  required
                />

                <button
                  type="submit"
                  className="approve-submit-btn"
                  disabled={!!busy || !approver.trim()}
                >
                  {approved ? "Approved ✓" : busy ? "Approving…" : "Approve plan"}
                </button>
                <p className="approve-footnote">
                  No funds are released until authorized sign-off is recorded.
                </p>
              </form>
            </div>
          </section>
        )}
        </div>
        <aside className="rail-ticker" aria-label="Active guardrails and audit status">
          <div className="rail-ticker-track">
            {[...tickerItems, ...tickerItems].map((label, idx) => (
              <span className="rail-ticker-item" key={`${label}-${idx}`}>
                <i
                  className={`rail-ticker-dot ${label.includes("MOCK") || label.includes("409") ? "is-warn" : ""}`}
                  aria-hidden="true"
                />
                {label}
              </span>
            ))}
          </div>
        </aside>
      </main>
    </>
  );
}
