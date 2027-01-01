import crypto from "node:crypto";
import { z } from "zod";
import {
  AuditRowSchema,
  FitRowSchema,
  ForecastRowSchema,
  PredictionRowSchema,
  TopicMapRowSchema,
  type AuditRow,
  type Brief,
  type FitRow,
  type ForecastRow,
  type PostRecord,
  type PredictionRow,
  type TopicMapRow,
} from "./schemas.js";
import type { PlanRepository } from "../db/repo.js";
import {
  stubAudit,
  stubFit,
  stubForecast,
  stubPredictCreators,
  stubTopicMap,
} from "../stubs/fakeAgents.js";

export interface AgentsOnFlags {
  influencer: boolean;
  trend: boolean;
  auditor: boolean;
}

export interface AgentOutputs {
  predictions: PredictionRow[] | null;
  forecasts: ForecastRow[] | null;
  topicMap: TopicMapRow[] | null;
  audit: AuditRow[] | null;
  fit: FitRow[];
  dataHash: string;
}

export function hashSnapshot(posts: PostRecord[]): string {
  const hash = crypto.createHash("sha256");
  const sorted = [...posts].sort((a, b) => a.post_id.localeCompare(b.post_id));
  for (const p of sorted) {
    const v = Number.isFinite(p.views) ? String(p.views) : "NaN";
    hash.update(`${p.post_id}|${p.creator_id}|${p.published_at}|${p.title ?? ""}|${v}\n`);
  }
  return hash.digest("hex");
}

function makeCacheKey(parts: string[]): string {
  return crypto.createHash("sha256").update(parts.join("::")).digest("hex");
}

async function callBridge<T>(
  bridgeUrl: string,
  endpoint: string,
  body: unknown,
  schema: z.ZodType<T>
): Promise<T> {
  const baseUrl = bridgeUrl.replace(/\/+$/, "");
  const timeoutMs = Number(process.env.BRIDGE_TIMEOUT_MS ?? 180_000);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${baseUrl}${endpoint}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`Bridge ${endpoint} failed with HTTP ${res.status}: ${await res.text()}`);
    }
    const json = await res.json();
    return schema.parse(json);
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      throw new Error(
        `Bridge ${endpoint} timed out after ${timeoutMs}ms. Ensure uvicorn is running on ${baseUrl}.`
      );
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

function serializePostsForBridge(posts: PostRecord[]) {
  return posts.map((p) => ({
    ...p,
    views: Number.isFinite(p.views) ? p.views : null,
  }));
}

export async function runAgents(options: {
  snapshotPosts: PostRecord[];
  brief: Brief;
  asOf: string;
  useStubs: boolean;
  bridgeUrl: string;
  repo?: PlanRepository | undefined;
  agentsOn?: Partial<AgentsOnFlags> | undefined;
  modelVersion?: string | undefined;
}): Promise<AgentOutputs> {
  const flags: AgentsOnFlags = {
    influencer: options.agentsOn?.influencer ?? true,
    trend: options.agentsOn?.trend ?? true,
    auditor: options.agentsOn?.auditor ?? true,
  };

  const dataHash = hashSnapshot(options.snapshotPosts);
  const modelVersion = options.modelVersion ?? (options.useStubs ? "stub-v1" : "live-v1");
  const bridgePosts = options.useStubs ? null : serializePostsForBridge(options.snapshotPosts);

  const cachedRun = async <T>(
    agentName: string,
    extraKeyParts: string[],
    compute: () => Promise<T>
  ): Promise<T> => {
    const key = makeCacheKey([agentName, options.asOf, dataHash, modelVersion, ...extraKeyParts]);
    const hit = options.repo?.getAgentCache<T>(key);
    if (hit !== null && hit !== undefined) return hit;
    const val = await compute();
    options.repo?.setAgentCache(key, agentName, val);
    return val;
  };

  const fit = flags.auditor
    ? await cachedRun(
        "fit",
        [JSON.stringify(options.brief.topics), JSON.stringify(options.brief.avoid)],
        async () => {
          if (options.useStubs) return stubFit(options.snapshotPosts, options.brief, options.asOf);
          return callBridge(
            options.bridgeUrl,
            "/fit",
            { posts: bridgePosts, as_of: options.asOf, brief: options.brief },
            z.array(FitRowSchema)
          );
        }
      )
    : Array.from(new Set(options.snapshotPosts.map((p) => p.creator_id))).map((creator_id) => ({
        creator_id,
        fits: true,
        reason: "Auditor disabled for this run",
      }));

  const predictions = flags.influencer
    ? await cachedRun("predict", [], async () => {
        const rows = options.useStubs
          ? stubPredictCreators(options.snapshotPosts, options.asOf)
          : await callBridge(
              options.bridgeUrl,
              "/predict",
              { posts: bridgePosts, as_of: options.asOf },
              z.array(PredictionRowSchema)
            );
        return rows.map((r) => {
          const [low, mid, high] = [r.log_low, r.log_mid, r.log_high].sort((a, b) => a - b) as [
            number,
            number,
            number,
          ];
          return { ...r, log_low: low, log_mid: mid, log_high: high };
        });
      })
    : null;

  const forecasts = flags.trend
    ? await cachedRun("forecast", [], async () => {
        if (options.useStubs) return stubForecast(options.snapshotPosts, options.asOf);
        return callBridge(
          options.bridgeUrl,
          "/forecast",
          { posts: bridgePosts, as_of: options.asOf },
          z.array(ForecastRowSchema)
        );
      })
    : null;

  const topicMap = flags.trend
    ? await cachedRun("topic_map", [], async () => {
        if (options.useStubs) return stubTopicMap(options.snapshotPosts, options.asOf);
        return callBridge(
          options.bridgeUrl,
          "/topic-map",
          { posts: bridgePosts, as_of: options.asOf },
          z.array(TopicMapRowSchema)
        );
      })
    : null;

  const audit = flags.auditor
    ? await cachedRun("audit", [], async () => {
        if (options.useStubs) return stubAudit(options.snapshotPosts, options.asOf);
        return callBridge(
          options.bridgeUrl,
          "/audit",
          { posts: bridgePosts, as_of: options.asOf },
          z.array(AuditRowSchema)
        );
      })
    : null;

  return { predictions, forecasts, topicMap, audit, fit, dataHash };
}