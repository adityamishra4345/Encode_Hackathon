import { useState } from "react";
import { DEFAULT_LIMITS, planClient } from "./api/planClient";

const PRESETS = [
  ["Sunscreen", "We sell a daily sunscreen. Reach first-time buyers aged 18 to 30. Topics: skincare, beauty, outdoor life. No medical claims. Budget 10 lakh."],
  ["Gaming headset", "Launch a budget gaming headset for students. Topics: gaming, technology reviews. Avoid violent or adult content. Budget 10 lakh."],
  ["Protein snack", "Repeat purchase for a high-protein snack for working adults. Topics: fitness, cooking, daily routines. Avoid extreme dieting. Budget 10 lakh."],
];
const STEPS = [["brief", "Brief"], ["confirm", "Confirm"], ["plan", "Plan"], ["why", "Why"], ["chat", "Chat"], ["approve", "Approve"]];
const LIMITS = [
  ["min_creators", "Fewest creators", "1"],
  ["max_mega_creators", "Most creators with 1M+ followers", "1"],
  ["max_posts_per_creator", "Most posts per creator", "1"],
  ["max_share_per_creator", "Largest share for one creator (0.35 = 35%)", "0.05"],
];

const RATES = [["Under 10,000", "₹5,000"], ["10,000 to 49,999", "₹12,000"], ["50,000 to 2,49,999", "₹40,000"], ["2,50,000 to 9,99,999", "₹1,20,000"], ["10,00,000 or more", "₹3,00,000"]];

const COLORS = ["#5b5fe0", "#12a594", "#f0983e", "#e5608a", "#3b9be5", "#8e6fd8", "#7cae4a"];

const inr = (v) => (v == null ? "—" : `₹${Number(v).toLocaleString("en-IN")}`);
const compact = new Intl.NumberFormat("en-IN", { notation: "compact", maximumFractionDigits: 1 });
const views = (v) => (v == null ? "—" : compact.format(v));
const list = (text) => text.split(",").map((s) => s.trim()).filter(Boolean);

function Range({ value, max }) {
  return (
    <span className="rail" aria-hidden="true" style={{ "--lo": value.low, "--mid": value.mid, "--hi": value.high, "--max": max }}>
      <i /><b />
    </span>
  );
}

export default function App() {
  const [step, setStep] = useState("brief");
  const [text, setText] = useState(PRESETS[0][1]);
  const [asOf, setAsOf] = useState("2026-10-01");
  const [brief, setBrief] = useState(null);
  const [plan, setPlan] = useState(null);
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
      setError({ code: err.status === 409 ? "OLD_VERSION" : err.code, message: err.message });
    } finally {
      setBusy("");
    }
  }

  const parse = (e) => {
    e.preventDefault();
    run("Reading your brief…", async () => {
      const parsed = await planClient.parseBrief(text);
      setBrief({ ...parsed, limits: { ...DEFAULT_LIMITS, ...parsed.limits } });
      setStep("confirm");
    });
  };

  const create = (e) => {
    e.preventDefault();
    const cleaned = { ...brief, topics: list(String(brief.topics ?? "")), avoid: list(String(brief.avoid ?? "")) };
    run("Building the plan. This can take up to a minute.", async () => {
      const next = await planClient.createPlan(cleaned, asOf);
      setPlan(next);
      setPicked(null);
      setMessages([]);
      setChanges([]);
      setStep("plan");
    });
  };

  const sync = () => run("Getting the latest version…", async () => setPlan(await planClient.getPlan(plan.plan_id)));

  const ask = (e) => {
    e.preventDefault();
    const message = question.trim();
    if (!message) return;
    run("Thinking…", async () => {
      const res = await planClient.sendMessage(plan.plan_id, message, plan.version);
      setMessages((m) => [...m, { me: true, text: message }, { text: res.reply }]);
      setQuestion("");
      if (res.plan_changed) setPlan(res.plan);
      setChanges(res.changes ?? []);
    });
  };

  const approve = (e) => {
    e.preventDefault();
    if (!approver.trim()) return;
    run("Approving…", async () => setPlan(await planClient.approvePlan(plan.plan_id, plan.version, approver.trim())));
  };

  const creators = plan?.creators ?? [];
  const chosen = creators.find((c) => c.creator_id === picked) ?? creators[0];
  const top = Math.max(1, ...creators.map((c) => c.expected.high));
  const budget = plan?.brief.budget_inr;
  const conflict = (id) => plan.disagreements?.find((d) => d.creator_id === id);
  const nameOf = (id) => [...creators, ...(plan.rejected ?? [])].find((c) => c.creator_id === id)?.name ?? id;
  const approved = plan?.status === "approved";

  const Conflict = ({ item }) => (
    <div className="conflict">
      <h3>{nameOf(item.creator_id)}: {item.decision}</h3>
      <p>{item.why}</p>
      <dl className="views small">
        <dt>Trend Scout</dt><dd>{item.trend_scout}</dd>
        <dt>Influencer Intel</dt><dd>{item.influencer_intel}</dd>
        <dt>Campaign Auditor</dt><dd>{item.campaign_auditor}</dd>
      </dl>
    </div>
  );

  return (
    <>
      <header className="top">
        <h1 className="brand" style={{ fontSize: 15 }}>Spend It Right</h1>
        <span className="tag">{planClient.isMock ? "Mock mode · sample data" : "Live API"}</span>
        {plan && <span className={`tag ${approved ? "ok" : ""}`}>v{plan.version} · {plan.status}</span>}
  <nav className="steps" aria-label="Plan steps">
          {STEPS.map(([id, label], i) => (
            <button key={id} aria-current={step === id ? "step" : undefined} disabled={(i === 1 && !brief) || (i > 1 && !plan)} onClick={() => setStep(id)}>{label}</button>
          ))}
        </nav>
        <span className="meta">{plan ? `${plan.plan_id} · as of ${plan.as_of}` : `as of ${asOf}`}</span>
      </header>

      <main>
        {busy && <div className="banner" role="status">{busy}</div>}
        {error && (
          <div className="banner bad row between" role="alert">
            <span>{error.code === "OLD_VERSION" ? "This plan changed since you opened it. Get the latest version, then try again." : error.message}</span>
            {error.code === "OLD_VERSION" && <button className="btn" onClick={sync}>Sync Latest Version</button>}
          </div>
        )}

        {step === "brief" && (
          <div className="split">
          <form className="panel stack hero" onSubmit={parse}>
            <h2>What are you promoting?</h2>
            <p className="muted">Say who it is for, the budget and anything to avoid.</p>
            <textarea rows={5} required aria-label="Campaign brief" value={text} onChange={(e) => setText(e.target.value)} />
            <div className="row">
              {PRESETS.map(([name, sample]) => <button type="button" className="btn" key={name} onClick={() => setText(sample)}>{name}</button>)}
            </div>
            <div className="row between">
              <label>Plan date<input type="date" required value={asOf} onChange={(e) => setAsOf(e.target.value)} /></label>
              <button className="btn primary" disabled={!!busy}>Read brief</button>
            </div>
          </form>
          <aside className="panel stack">
            <h3>Price per post</h3>
            <dl className="rates">{RATES.map(([band, price]) => <div key={band}><dt>{band} followers</dt><dd>{price}</dd></div>)}</dl>
            <h3>Every plan follows these limits</h3>
            <ul className="muted small"><li>At least four creators</li><li>No more than two with 10 lakh or more followers</li><li>No more than three posts from one creator</li><li>No more than 35% of the budget on one creator</li></ul>
          </aside>
          </div>
        )}

        {step === "confirm" && brief && (
          <form className="narrow stack" onSubmit={create}>
            <h2>Check the brief and limits</h2>
            <div className="fields">
              {[["brand", "Brand"], ["goal", "Goal"], ["topics", "Topics, separated by commas"], ["avoid", "Avoid, separated by commas"]].map(([key, label]) => (
                <label key={key}>{label}<input value={brief[key] ?? ""} onChange={(e) => setBrief({ ...brief, [key]: e.target.value })} /></label>
              ))}
              <label>Budget in rupees<input type="number" min="1" required value={brief.budget_inr ?? ""} onChange={(e) => setBrief({ ...brief, budget_inr: Number(e.target.value) })} /></label>
              {LIMITS.map(([key, label, inc]) => (
                <label key={key}>{label}<input type="number" min="0" step={inc} required value={brief.limits[key]} onChange={(e) => setBrief({ ...brief, limits: { ...brief.limits, [key]: Number(e.target.value) } })} /></label>
              ))}
            </div>
            <div className="row"><button className="btn primary" disabled={!!busy}>Create plan</button></div>
          </form>
        )}

        {step === "plan" && plan && (
          <>
            <section className="summary">
              <div className="lead"><span className="muted">Expected views</span><strong>{views(plan.total_expected.mid)}</strong><span className="muted small">8 in 10 chance: {views(plan.total_expected.low)} to {views(plan.total_expected.high)}</span></div>
              <div><span className="muted">Planned spend</span><strong>{inr(plan.spent_inr)}</strong><span className="muted small">of {inr(budget)}</span><div className="meter" style={{ "--v": plan.spent_inr, "--max": budget }}><i /></div></div>
              <div><span className="muted">Creators backed</span><strong>{creators.length}</strong><span className="muted small">at least {plan.brief.limits.min_creators} required</span></div>
              <div><span className="muted">AI cost for this plan</span><strong>{inr(plan.meta?.llm_cost_inr)}</strong><span className="muted small">ready in {plan.meta?.seconds ?? "—"} seconds</span></div>
            </section>
            {plan.disagreements?.map((d) => (
              <section className="verdict" key={d.creator_id}>
                <div className="call"><span>Agents disagreed</span><strong>{nameOf(d.creator_id)} {d.decision}</strong><p>{d.why}</p></div>
                {[["Trend Scout", d.trend_scout], ["Influencer Intel", d.influencer_intel], ["Campaign Auditor", d.campaign_auditor]].map(([agent, finding]) => (
                  <div key={agent}><span className="muted small">{agent}</span><p>{finding}</p></div>
                ))}
              </section>
            ))}
            {chosen && <div className="grid">
            <section className="panel chart">
              <div className="row between"><div><h3>Expected views by creator</h3><p className="muted small">Each capsule is the 8 in 10 range. The dot is the middle estimate. Select one to see why.</p></div><span className="tag">Top of chart: {views(top)}</span></div>
              <div className="cols">
                {creators.map((c, i) => (
                  <button key={c.creator_id} className="col" aria-pressed={c === chosen} onClick={() => setPicked(c.creator_id)} style={{ "--lo": c.expected.low, "--mid": c.expected.mid, "--hi": c.expected.high, "--max": top, "--i": i }}>
                    <span className="plot"><em>{views(c.expected.mid)}</em><i /><b /></span>
                    <strong>{c.name}</strong><span className="muted small">{inr(c.amount_inr)}</span>
                  </button>
                ))}
              </div>
            </section>
            <section className="panel stack">
              <h3>Budget split</h3>
              <div className="donut">
                <svg viewBox="0 0 42 42" role="img" aria-label="Share of planned spend by creator">
                  {creators.map((c, i) => <circle key={c.creator_id} r="15.9155" cx="21" cy="21" pathLength={plan.spent_inr} stroke={COLORS[i % COLORS.length]} className={c === chosen ? "on" : ""} strokeDasharray={`${c.amount_inr} ${plan.spent_inr}`} strokeDashoffset={-creators.slice(0, i).reduce((t, x) => t + x.amount_inr, 0)} onClick={() => setPicked(c.creator_id)} />)}
                </svg>
                <div><strong>{inr(chosen.amount_inr)}</strong><span className="muted small">{chosen.name}</span></div>
              </div>
              <div className="legend">{creators.map((c, i) => <button key={c.creator_id} onClick={() => setPicked(c.creator_id)}><i style={{ background: COLORS[i % COLORS.length] }} />{c.name}</button>)}</div>
              <h3>Trust by creator</h3>
              <div>{creators.map((c, i) => <div className="trust small" key={c.creator_id}><span>{c.name}</span><div className="meter" style={{ "--v": c.trust, "--max": 1 }}><i style={{ background: COLORS[i % COLORS.length] }} /></div><b>{c.trust}</b></div>)}</div>
            </section>
            </div>}
            {!chosen ? <p className="muted">No creator fits these limits. Change the brief or limits and create the plan again.</p> : (
              <div className="split">
                <div className="table">
                  <div className="creator axis small muted" aria-hidden="true"><span>Creator</span><span className="range scale"><span>0</span><span>{views(top)} views</span></span><span className="right">Amount</span></div>
                  {creators.map((c) => (
                    <button key={c.creator_id} style={{ "--i": creators.indexOf(c) }} className="creator" aria-pressed={c === chosen} onClick={() => setPicked(c.creator_id)}>
                      <span className="who"><i className="avatar">{c.name.split(" ").map((w) => w[0]).join("").slice(0, 2)}</i><span><strong>{c.name}</strong><br /><span className="muted small">{views(c.followers)} followers{conflict(c.creator_id) && " · agents disagreed"}</span></span></span>
                      <span className="range"><Range value={c.expected} max={top} /><span className="muted small">{views(c.expected.low)} to {views(c.expected.high)} views</span></span>
                      <span className="right"><strong>{inr(c.amount_inr)}</strong><br /><span className="muted small">{c.posts} × {inr(c.price_per_post_inr)}</span></span>
                    </button>
                  ))}
                  <p className="muted small" style={{ marginTop: 12 }}>The bar shows where views should land 8 times out of 10. The white mark is the middle estimate. A longer bar means more risk. Past posts suggest what may work; they do not prove it.</p>
                </div>
                <aside className="panel drawer stack" aria-live="polite">
                  <div className="row between" style={{ flexWrap: "nowrap" }}><div><h3>{chosen.name}</h3><p className="muted small">Usually gets {views(chosen.usual_result)} views · trust score out of 1</p></div><span className="ring" style={{ "--t": chosen.trust }}><b>{chosen.trust}</b></span></div>
                  <div><h3>Why this creator</h3><ul>{chosen.reasons?.map((r) => <li key={r}>{r}</li>)}</ul></div>
                  <div><h3>Evidence</h3><ul className="muted small">{chosen.evidence?.map((e) => <li key={e.id}>{e.note} ({e.id})</li>)}</ul></div>
                  {conflict(chosen.creator_id) && <Conflict item={conflict(chosen.creator_id)} />}
                </aside>
              </div>
            )}
          </>
        )}

        {step === "why" && plan && (
          <div className="narrow stack">
            <h2>Left out, and why</h2>
            <div>
              {plan.rejected?.map((r) => (
                <div className="reject" key={r.creator_id}>
                  <div className="row between"><h3>{r.name}</h3><span className="bad-text small">trust {r.trust} out of 1</span></div>
                  <p className="muted">{r.reason}</p>
                </div>
              ))}
              {!plan.rejected?.length && <p className="muted">No rejected creators were returned.</p>}
            </div>
            <h2>Where the agents disagreed</h2>
            {plan.disagreements?.map((d) => <Conflict key={d.creator_id} item={d} />)}
            {!plan.disagreements?.length && <p className="muted">The agents agreed on this plan.</p>}
            <h2>What would change the plan</h2>
            <ul>{plan.would_change_if?.map((w) => <li key={w}>{w}</li>)}</ul>
          </div>
        )}

        {step === "chat" && plan && (
          <div className="narrow stack">
            <h2>Ask about this plan</h2>
            {changes.length > 0 && <div className="banner good">{changes.map((c) => <div key={String(c)}>{String(c)}</div>)}</div>}
            {messages.map((m, i) => <div key={i} className={`msg ${m.me ? "me" : ""}`}>{m.text}</div>)}
            <div className="row">
              {["Why not Creator F?", "Cut the budget to ₹6,00,000"].map((q) => <button className="btn" key={q} onClick={() => setQuestion(q)}>{q}</button>)}
            </div>
            <form className="row" style={{ flexWrap: "nowrap" }} onSubmit={ask}>
              <input aria-label="Your question" placeholder="Ask a question or request a change" value={question} onChange={(e) => setQuestion(e.target.value)} />
              <button className="btn primary" disabled={!!busy}>Send</button>
            </form>
          </div>
        )}

        {step === "approve" && plan && (
          <form className="narrow panel stack" onSubmit={approve}>
            <h2>{approved ? "Plan approved" : "Approve this plan"}</h2>
            <p>{inr(plan.spent_inr)} across {creators.length} creators, version {plan.version}.</p>
            {approved ? <div className="banner good">Approved by {plan.approved_by}.</div> : (
              <>
                <p className="muted">No money is spent until a person approves.</p>
                <label>Your name<input required value={approver} onChange={(e) => setApprover(e.target.value)} /></label>
                <div className="row"><button className="btn approve" disabled={!!busy}>Approve plan</button></div>
              </>
            )}
          </form>
        )}
      </main>
    </>
  );
}
