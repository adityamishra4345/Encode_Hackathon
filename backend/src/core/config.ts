import fs from "node:fs";
import path from "node:path";
import YAML from "yaml";
import { z } from "zod";
import "dotenv/config";

export const ConfigSchema = z.object({
  collection_date: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).nullable(),
  timezone: z.string().min(1).default("Asia/Kolkata"),
  rate_card: z.array(z.tuple([z.number().int().positive(), z.number().int().positive()])).min(1),
  mega_followers: z.number().int().positive(),
  default_budget_inr: z.number().int().positive(),
  eligibility: z.object({
    window_days: z.number().int().positive(),
    min_posts: z.number().int().positive(),
  }),
  publish: z.object({
    half_life_weeks: z.number().positive(),
    windows: z.number().int().positive(),
    dorm_min_days: z.number().int().positive(),
  }),
  planner: z.object({
    lambda: z.number().min(0).max(1),
    beta: z.number().min(0),
    epsilon: z.number().positive(),
    seed: z.number().int(),
  }),
  portfolio: z.object({
    k: z.number().int().positive(),
    alpha: z.number().min(0).max(1),
  }),
  simulation: z.object({
    draws: z.number().int().positive(),
    rho: z.number().min(0).max(1),
  }),
  rules: z.object({
    trust_mode: z.enum(["absolute", "percentile"]),
    reject_below: z.number().min(0).max(1),
    borderline_below: z.number().min(0).max(1),
    growth_above: z.number().positive(),
    weak_mid_below: z.number(),
    strong_mid_above: z.number(),
    wide_percentile: z.number().min(0).max(100),
  }),
  llm: z.object({
    mode: z.enum(["live", "replay", "off"]),
    provider: z.literal("groq"),
    model: z.string().min(1),
    reasoning_effort: z.enum(["low", "medium", "high"]),
    price_in_per_million_usd: z.number().nonnegative(),
    price_out_per_million_usd: z.number().nonnegative(),
    usd_inr: z.number().positive().nullable(),
    timeout_s: z.number().positive(),
  }),
});

export type AppConfig = z.infer<typeof ConfigSchema>;

const TunedOverridesSchema = z.object({
  lambda: z.number().min(0).max(1).optional(),
  beta: z.number().min(0).optional(),
  alpha: z.number().min(0).max(1).optional(),
  half_life_weeks: z.number().positive().optional(),
});

export function loadConfig(configPath = path.resolve(process.cwd(), "config.yaml"), tunedPath?: string): AppConfig {
  const rawYaml = fs.readFileSync(configPath, "utf8");
  const parsed = ConfigSchema.parse(YAML.parse(rawYaml));

  if (parsed.llm.usd_inr === null) {
    throw new Error("config.yaml has llm.usd_inr set to null. Please provide a valid USD/INR exchange rate before starting.");
  }

  const resolvedTunedPath = tunedPath ?? path.resolve(path.dirname(configPath), "tuned.yaml");
  if (fs.existsSync(resolvedTunedPath)) {
    const tunedRaw = YAML.parse(fs.readFileSync(resolvedTunedPath, "utf8")) ?? {};
    const tuned = TunedOverridesSchema.parse(tunedRaw);
    if (tuned.lambda !== undefined) parsed.planner.lambda = tuned.lambda;
    if (tuned.beta !== undefined) parsed.planner.beta = tuned.beta;
    if (tuned.alpha !== undefined) parsed.portfolio.alpha = tuned.alpha;
    if (tuned.half_life_weeks !== undefined) parsed.publish.half_life_weeks = tuned.half_life_weeks;
  }

  return parsed;
}

export function getPricePerPost(followers: number, rateCard: [number, number][]): number {
  const sorted = [...rateCard].sort((a, b) => a[0] - b[0]);
  let price: number | null = null;
  for (const [minFollowers, bandPrice] of sorted) {
    if (followers >= minFollowers) {
      price = bandPrice;
    } else {
      break;
    }
  }
  if (price === null) {
    throw new Error(`No rate card band matches followers=${followers}`);
  }
  return price;
}