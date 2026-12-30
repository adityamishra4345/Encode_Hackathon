import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { getPricePerPost, loadConfig } from "../src/core/config.js";
import { cleanDataset } from "../src/core/data.js";
import { snapshot } from "../src/core/snapshot.js";
import { generateFakeData } from "../src/stubs/fakeData.js";
import {
  stubAudit,
  stubFit,
  stubForecast,
  stubPredictCreators,
  stubTopicMap,
} from "../src/stubs/fakeAgents.js";
import {
  AuditRowSchema,
  FitRowSchema,
  ForecastRowSchema,
  PredictionRowSchema,
  TopicMapRowSchema,
} from "../src/core/schemas.js";

describe("Phase 1: Config & Rate Card", () => {
  it("loads config.yaml and hits exact price band edges", () => {
    const cfg = loadConfig(path.resolve(process.cwd(), "config.yaml"));
    expect(getPricePerPost(1, cfg.rate_card)).toBe(5000);
    expect(getPricePerPost(9999, cfg.rate_card)).toBe(5000);
    expect(getPricePerPost(10000, cfg.rate_card)).toBe(12000);
    expect(getPricePerPost(49999, cfg.rate_card)).toBe(12000);
    expect(getPricePerPost(50000, cfg.rate_card)).toBe(40000);
    expect(getPricePerPost(249999, cfg.rate_card)).toBe(40000);
    expect(getPricePerPost(250000, cfg.rate_card)).toBe(120000);
    expect(getPricePerPost(999999, cfg.rate_card)).toBe(120000);
    expect(getPricePerPost(1000000, cfg.rate_card)).toBe(300000);
  });

  it("throws on startup if llm.usd_inr is null", () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "sir-cfg-"));
    const cfgText = fs
      .readFileSync(path.resolve(process.cwd(), "config.yaml"), "utf8")
      .replace(/usd_inr:\s*[\d.]+/, "usd_inr: null");
    const tmpCfg = path.join(tmpDir, "config.yaml");
    fs.writeFileSync(tmpCfg, cfgText, "utf8");

    expect(() => loadConfig(tmpCfg)).toThrow(/usd_inr/i);
  });
});

describe("Phase 1: Data Loader & Bad Value Skip Rules", () => {
  it("drops bad rows, handles fallback name/collected_at, and preserves null titles", () => {
    const rawCreators = [
      { creator_id: "c1", name: "Alice", followers: "50000" },
      { creator_id: "c2", name: "   ", followers: "15000" }, // bad name -> c2
      { creator_id: "c3", name: "BadFollowers0", followers: "0" }, // dropped
      { creator_id: "c4", name: "BadFollowersNeg", followers: "-100" }, // dropped
      { creator_id: "c5", name: "BadFollowersNaN", followers: "NaN" }, // dropped
    ];

    const rawPosts = [
      { post_id: "p1", creator_id: "c1", published_at: "2026-10-01", title: "Good post", views: "1000", collected_at: "2026-11-01" },
      { post_id: "p1", creator_id: "c1", published_at: "2026-10-02", title: "Duplicate", views: "2000", collected_at: "2026-11-01" }, // dup
      { post_id: "p2", creator_id: "c1", published_at: "2026-10-03", title: "NULL", views: "1500", collected_at: "2026-11-01" }, // null title kept
      { post_id: "p3", creator_id: "c1", published_at: "2026-10-04", title: "Zero views", views: "0", collected_at: "2026-11-01" }, // dropped
      { post_id: "p4", creator_id: "c1", published_at: "2026-10-05", title: "Neg views", views: "-50", collected_at: "2026-11-01" }, // dropped
      { post_id: "p5", creator_id: "c1", published_at: "2026-11-05", title: "After collected", views: "500", collected_at: "2026-11-01" }, // dropped
      { post_id: "p6", creator_id: "c3", published_at: "2026-10-05", title: "Dropped creator post", views: "500", collected_at: "2026-11-01" }, // dropped
      { post_id: "p7", creator_id: "c2", published_at: "2026-10-06", title: "Fallback collected_at", views: "800", collected_at: "None" }, // fallback
    ];

    const cleaned = cleanDataset(rawCreators, rawPosts, {
      timezone: "Asia/Kolkata",
      collectionDateConfig: "2026-11-01",
    });

    expect(cleaned.creators.map((c) => c.creator_id)).toEqual(["c1", "c2"]);
    expect(cleaned.creators[1]?.name).toBe("c2");
    expect(cleaned.posts.map((p) => p.post_id)).toEqual(["p1", "p2", "p7"]);
    expect(cleaned.posts.find((p) => p.post_id === "p2")?.title).toBeNull();
    expect(cleaned.posts.find((p) => p.post_id === "p7")?.collected_at).toBe("2026-11-01");
    expect(cleaned.drops.creators_bad_followers).toBe(3);
    expect(cleaned.drops.posts_duplicate_id).toBe(1);
    expect(cleaned.drops.posts_bad_views).toBe(2);
    expect(cleaned.drops.posts_after_collected_at).toBe(1);
    expect(cleaned.drops.posts_unknown_creator).toBe(1);
  });
});

describe("Phase 1: Snapshot Time Cut-Off", () => {
  it("drops posts >= as_of and masks recent views as NaN (not 0) for single collection date", () => {
    const posts = [
      { post_id: "old", creator_id: "c1", published_at: "2026-10-01", title: "Old", views: 5000, collected_at: "2026-11-01" },
      { post_id: "edge7", creator_id: "c1", published_at: "2026-10-08", title: "7d before", views: 4000, collected_at: "2026-11-01" },
      { post_id: "recent", creator_id: "c1", published_at: "2026-10-12", title: "3d before", views: 3000, collected_at: "2026-11-01" },
      { post_id: "on_day", creator_id: "c1", published_at: "2026-10-15", title: "On as_of", views: 2000, collected_at: "2026-11-01" },
      { post_id: "future", creator_id: "c1", published_at: "2026-10-20", title: "Future", views: 1000, collected_at: "2026-11-01" },
    ];

    const snap = snapshot(posts, "2026-10-15", true);
    expect(snap.map((p) => p.post_id)).toEqual(["old", "edge7", "recent"]);
    expect(snap.find((p) => p.post_id === "old")?.views).toBe(5000);
    expect(snap.find((p) => p.post_id === "edge7")?.views).toBe(4000);
    const recentViews = snap.find((p) => p.post_id === "recent")?.views;
    expect(Number.isNaN(recentViews)).toBe(true);
    expect(recentViews).not.toBe(0);
    // Original array is untouched
    expect(posts.find((p) => p.post_id === "recent")?.views).toBe(3000);
  });
});

describe("Phase 1: Fake Data & Stubs", () => {
  it("generates 300 creators across all 5 price bands with 60 posts each and valid deterministic stubs", () => {
    const cfg = loadConfig(path.resolve(process.cwd(), "config.yaml"));
    const data = generateFakeData();
    expect(data.creators).toHaveLength(300);
    expect(data.posts).toHaveLength(300 * 60);

    const distinctPrices = new Set(data.creators.map((c) => getPricePerPost(c.followers, cfg.rate_card)));
    expect(distinctPrices.size).toBe(5);

    const snap = snapshot(data.posts, "2026-10-01", true);
    const preds1 = stubPredictCreators(snap, "2026-10-01");
    const preds2 = stubPredictCreators(snap, "2026-10-01");
    expect(preds1).toEqual(preds2);
    expect(preds1.length).toBe(300);
    PredictionRowSchema.parse(preds1[0]);

    const forecast = stubForecast(snap, "2026-10-01");
    expect(forecast).toHaveLength(50);
    ForecastRowSchema.parse(forecast[0]);

    const tmap = stubTopicMap(snap.slice(0, 20), "2026-10-01");
    expect(tmap.length).toBeGreaterThanOrEqual(20);
    TopicMapRowSchema.parse(tmap[0]);

    const audits = stubAudit(snap, "2026-10-01");
    expect(audits).toHaveLength(300);
    AuditRowSchema.parse(audits[0]);

    const brief = {
      brand: "Sunscreen",
      goal: "Reach",
      audience: "18-30",
      topics: ["skincare"],
      avoid: ["medical claims"],
      budget_inr: 1000000,
      limits: { min_creators: 4, max_mega_creators: 2, max_posts_per_creator: 3, max_share_per_creator: 0.35 },
      exclude_creator_ids: [],
    };
    const fits = stubFit(snap, brief, "2026-10-01");
    const fitRate = fits.filter((f) => f.fits).length / fits.length;
    expect(fitRate).toBeGreaterThan(0.55);
    expect(fitRate).toBeLessThan(0.85);
    FitRowSchema.parse(fits[0]);
  });
});