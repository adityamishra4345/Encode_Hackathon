const USE_MOCK = import.meta.env.VITE_USE_MOCK !== "false";
const API_BASE =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api";

export const MOCK_DB_PAYLOAD = {
  datasetMeta: {
    engine: "PostgreSQL",
    synced: true,
    lastSyncLabel: "synced 2m ago",
    creatorsCount: 320,
    windowLabel: "12m window",
    unseenHoldoutPct: 10,
    platform: "YouTube",
    splitDates: "Train: prior window · Tune: 8w · Test: 8w",
    sources:
      "Public YouTube channel/video records (licensed metadata); known gap: Shorts <15s excluded.",
  },
  brief: {
    id: "brief-sunscreen-01",
    title: "Sunscreen for Daily Use",
    goal: "Reach first-time buyers aged 18–30",
    topics: ["Skincare", "Outdoor life", "Beauty routines"],
    avoid: ["Medical claims"],
    budgetTotal: 1000000,
  },
  runMeta: {
    planVersion: "v2.1-aud-0482",
    llmCostInr: 0.42,
    latencySec: 1.2,
    modelStack: "Influencer-Intel-v1 · TrendScout-v1 · Auditor-v1",
    approvedBy: null,
    approvedAt: null,
  },
  baselineSummary: {
    expectedViews: 1530000,
    label: "Most-Followed Baseline",
  },
  creators: [
    {
      id: "c1",
      handle: "@DailyGlow_YT",
      tier: "Mega",
      subscribers: "1.2M",
      isMega: true,
      avatar: "https://api.dicebear.com/9.x/notionists/svg?seed=DailyGlow",
      posts: 1,
      ratePerPost: 300000,
      expectedViews: 1600000,
      rangeLow: 1200000,
      rangeHigh: 2100000,
      auditorFit: 89,
      status: "On Brief",
      unseenCreator: false,
      color: "#1e293b",
      recentVideos: [
        { title: "Morning SPF Under ₹500", views: "1.4M views" },
        { title: "Summer SPF Myths Tested", views: "1.8M views" },
      ],
      agents: {
        trendScout:
          "Strong match with #DailySkincareRoutine (+34% 4-week forecast).",
        influencerIntel:
          "Expected 1.6M views (80% interval: 1.2M–2.1M). Low volatility.",
        campaignAuditor:
          "Pass. 45 videos audited; no 5× spikes, silence gaps, or topic shifts.",
      },
      evidence:
        "Consistent 12-month skincare cadence; stays strictly within 30% cap.",
    },
    {
      id: "c2",
      handle: "@TheBeautyLab",
      tier: "Macro",
      subscribers: "680k",
      isMega: false,
      avatar: "https://api.dicebear.com/9.x/notionists/svg?seed=BeautyLab",
      posts: 2,
      ratePerPost: 120000,
      expectedViews: 840000,
      rangeLow: 690000,
      rangeHigh: 1100000,
      auditorFit: 84,
      status: "On Brief",
      unseenCreator: false,
      color: "#f95738",
      recentVideos: [
        { title: "My Everyday SPF Routine", views: "420k views" },
        { title: "Sunscreen Review: What Works", views: "310k views" },
      ],
      agents: {
        trendScout:
          "High alignment with #DailySkincareRoutine forecast (+34% growth).",
        influencerIntel:
          "Expected 840k views (80% interval: 690k–1.1M), low volatility.",
        campaignAuditor:
          "Pass. 40 videos audited; no 5× spikes or silence gaps detected.",
      },
      evidence:
        "Reliable sunscreen routine series; lower variance than mega peers.",
    },
    {
      id: "c3",
      handle: "@AaravVlogs",
      tier: "Mid-Tier",
      subscribers: "120k",
      isMega: false,
      avatar: "https://api.dicebear.com/9.x/notionists/svg?seed=Aarav",
      posts: 2,
      ratePerPost: 40000,
      expectedViews: 280000,
      rangeLow: 210000,
      rangeHigh: 340000,
      auditorFit: 87,
      status: "On Brief",
      unseenCreator: true,
      color: "#4f46e5",
      recentVideos: [
        { title: "College Outdoor Day Vlog", views: "135k views" },
        { title: "Minimal Travel Skincare Kit", views: "160k views" },
      ],
      agents: {
        trendScout: "Rising in #OutdoorSkincare (+28% forecast growth).",
        influencerIntel:
          "Unseen holdout creator predicted from prior 10 posts.",
        campaignAuditor: "Pass. Steady weekly upload cadence, zero anomalies.",
      },
      evidence:
        "Absorbs ₹40,000 reallocated from @skin_glow after auditor flag.",
    },
    {
      id: "c4",
      handle: "@SkincareWithAnya",
      tier: "Micro",
      subscribers: "32k",
      isMega: false,
      avatar: "https://api.dicebear.com/9.x/notionists/svg?seed=Anya",
      posts: 3,
      ratePerPost: 12000,
      expectedViews: 115000,
      rangeLow: 95000,
      rangeHigh: 140000,
      auditorFit: 92,
      status: "On Brief",
      unseenCreator: false,
      color: "#818cf8",
      recentVideos: [
        { title: "Reapplying SPF Over Makeup", views: "41k views" },
        { title: "Gel vs Cream Sunscreen", views: "38k views" },
      ],
      agents: {
        trendScout: "Top organic fit for #SkincareBasics (+22% growth).",
        influencerIntel:
          "Narrowest 80% interval across the selected YouTube roster.",
        campaignAuditor:
          "Pass. Highest brief-fit score (92%), no medical claims.",
      },
      evidence: "High comment-to-view ratio on routine breakdowns.",
    },
  ],
  mostFollowedBaseline: [
    {
      id: "b1",
      handle: "@MegaGlamIndia",
      tier: "Mega",
      subscribers: "3.4M",
      isMega: true,
      avatar: "https://api.dicebear.com/9.x/notionists/svg?seed=MegaGlam",
      posts: 1,
      ratePerPost: 300000,
      expectedViews: 920000,
      rangeLow: 400000,
      rangeHigh: 1700000,
      auditorFit: 58,
      status: "Topic Shift",
      unseenCreator: false,
      color: "#64748b",
      recentVideos: [],
      agents: {
        trendScout: "Declining relevance to daily SPF.",
        influencerIntel: "Wide baseline interval.",
        campaignAuditor: "Flagged: drifted into celebrity gossip.",
      },
      evidence: "Selected solely by subscriber count.",
    },
    {
      id: "b2",
      handle: "@GlowExpert",
      tier: "Macro",
      subscribers: "920k",
      isMega: false,
      avatar: "https://api.dicebear.com/9.x/notionists/svg?seed=GlowExpert",
      posts: 2,
      ratePerPost: 120000,
      expectedViews: 610000,
      rangeLow: 220000,
      rangeHigh: 1200000,
      auditorFit: 41,
      status: "Spike Alert",
      unseenCreator: false,
      color: "#94a3b8",
      recentVideos: [],
      agents: {
        trendScout: "High volume, mixed brief fit.",
        influencerIntel: "Distorted by anomalous surge.",
        campaignAuditor: "Flagged: 5× view spike over 2-week window.",
      },
      evidence: "Ignores anomaly flags and risk dispersion.",
    },
  ],
  disagreements: [
    {
      id: "d1",
      creator: "@skin_glow",
      favoredBy: "Trend Scout",
      flaggedBy: "Campaign Auditor",
      conflict:
        "Trend Scout ranked @skin_glow top-5 for #DailySkincareRoutine, while Campaign Auditor flagged a 1/3-history upload silence gap.",
      resolution:
        "Planner dropped @skin_glow and shifted ₹40,000 to @AaravVlogs.",
    },
  ],
  rejectedCandidates: [
    {
      id: "r1",
      handle: "@GlowExpert",
      tier: "Macro",
      code: "AUD_SPIKE_5X",
      reason:
        "5× view spike detected in a 2-week window; excluded from AI plan.",
    },
    {
      id: "r2",
      handle: "@RohanSkincare",
      tier: "Mega",
      code: "CAP_35_PCT",
      reason:
        "Requested ₹4,00,000, violating the 35% single-creator budget cap.",
    },
  ],
  scenarios: [
    "Cut budget to ₹6,00,000 → drops 1 mega post, keeps ≥4 YouTube creators, tightens risk.",
    "If #OutdoorBeauty growth exceeds +35% → re-evaluates mid-tier outdoor channels.",
  ],
};

export async function loadPlanFromDb(briefId = "brief-sunscreen-01") {
  if (USE_MOCK) {
    await new Promise((r) => setTimeout(r, 150));
    return structuredClone(MOCK_DB_PAYLOAD);
  }
  const res = await fetch(`${API_BASE}/plans/${encodeURIComponent(briefId)}`);
  if (!res.ok) throw new Error("Failed to load DB-backed plan");
  return res.json();
}

export async function queryCopilotDb(message, planVersion, currentBudget) {
  if (USE_MOCK) {
    const q = message.toLowerCase();
    const match = q.match(/(\d[\d,]*)/);
    if (q.includes("budget") || q.includes("cut") || match) {
      const parsed = match ? Number(match[1].replace(/,/g, "")) : 600000;
      const nextBudget = parsed < 50000 ? parsed * 100000 : parsed;
      return {
        reply: `Recalculated ${planVersion} for ₹${nextBudget.toLocaleString("en-IN")} while enforcing all 4 constraints.`,
        updatedBudget: nextBudget,
      };
    }
    return {
      reply:
        "@GlowExpert was rejected under AUD_SPIKE_5X (Campaign Auditor), not follower count.",
      updatedBudget: null,
    };
  }
  const res = await fetch(`${API_BASE}/copilot`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, planVersion, currentBudget }),
  });
  if (!res.ok) throw new Error("Co-pilot query failed");
  return res.json();
}

export async function approvePlanInDb(planVersion) {
  if (USE_MOCK) {
    return {
      approvedBy: "Brand Manager (Local)",
      approvedAt: new Date().toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
    };
  }
  const res = await fetch(
    `${API_BASE}/plans/${encodeURIComponent(planVersion)}/approve`,
    { method: "POST" },
  );
  if (!res.ok) throw new Error("Approval failed");
  return res.json();
}
