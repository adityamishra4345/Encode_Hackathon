import crypto from "node:crypto";
import Groq from "groq-sdk";
import type { z } from "zod";
import type { AppConfig } from "../core/config.js";
import type { PlanRepository } from "../db/repo.js";

export interface LlmCallResult<T> {
  ok: boolean;
  data?: T | undefined;
  error?: string | undefined;
  cached: boolean;
  tokens_in: number;
  tokens_out: number;
  cost_inr: number;
  seconds: number;
}

export interface LlmTransportResponse {
  content: string;
  tokens_in: number;
  tokens_out: number;
}

export type LlmTransport = (params: {
  model: string;
  reasoning_effort: "low" | "medium" | "high";
  temperature: number;
  messages: Array<{ role: "system" | "user" | "assistant"; content: string }>;
  jsonSchemaName: string;
  jsonSchema: Record<string, unknown>;
  timeoutMs: number;
}) => Promise<LlmTransportResponse>;

function canonicalStringify(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((v) => canonicalStringify(v)).join(",")}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj).sort();
  return `{${keys
    .map((k) => `${JSON.stringify(k)}:${canonicalStringify(obj[k])}`)
    .join(",")}}`;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function extractRetryAfterMs(err: unknown): number | null {
  if (!err || typeof err !== "object") return null;
  const status = (err as { status?: number }).status;
  if (status !== 429) return null;

  const headers = (err as { headers?: Record<string, string> | { get?: (k: string) => string | null } }).headers;
  let raw: string | null | undefined;
  if (headers && typeof headers === "object") {
    if ("get" in headers && typeof headers.get === "function") {
      raw = headers.get("retry-after");
    } else {
      raw = (headers as Record<string, string>)["retry-after"];
    }
  }
  const parsedSec = raw ? Number(raw) : NaN;
  return Number.isFinite(parsedSec) && parsedSec > 0 ? parsedSec * 1000 : 1000;
}

export class LlmClient {
  private readonly config: AppConfig["llm"];
  private readonly repo?: PlanRepository | undefined;
  private readonly transport: LlmTransport;
  private queue: Promise<void> = Promise.resolve();

  constructor(options: {
    config: AppConfig["llm"];
    repo?: PlanRepository | undefined;
    apiKey?: string | undefined;
    transport?: LlmTransport | undefined;
  }) {
    this.config = options.config;
    this.repo = options.repo;

    if (options.transport) {
      this.transport = options.transport;
    } else {
      const apiKey = options.apiKey ?? process.env.GROQ_API_KEY ?? "";
      const client = apiKey ? new Groq({ apiKey }) : null;

      this.transport = async (params) => {
        if (!client) {
          throw new Error("GROQ_API_KEY is not set.");
        }
        // Cast payload to allow Groq-specific reasoning_effort & json_schema fields cleanly
        const createPayload = {
          model: params.model,
          temperature: params.temperature,
          reasoning_effort: params.reasoning_effort,
          messages: params.messages,
          response_format: {
            type: "json_schema" as const,
            json_schema: {
              name: params.jsonSchemaName,
              strict: true,
              schema: params.jsonSchema,
            },
          },
        };

        const completion = await client.chat.completions.create(
          createPayload as unknown as Parameters<typeof client.chat.completions.create>[0],
          { timeout: params.timeoutMs }
        );

        const chatComp = completion as Groq.Chat.Completions.ChatCompletion;
        const content = chatComp.choices[0]?.message?.content ?? "";
        const tokens_in = chatComp.usage?.prompt_tokens ?? 0;
        const tokens_out = chatComp.usage?.completion_tokens ?? 0;
        return { content, tokens_in, tokens_out };
      };
    }
  }

  get model(): string {
    return this.config.model;
  }

  get mode(): AppConfig["llm"]["mode"] {
    return this.config.mode;
  }

  computeCostInr(tokensIn: number, tokensOut: number): number {
    const usdInr = this.config.usd_inr ?? 0;
    return (
      ((tokensIn * this.config.price_in_per_million_usd +
        tokensOut * this.config.price_out_per_million_usd) /
        1e6) *
      usdInr
    );
  }

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.queue.then(fn, fn);
    this.queue = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }

  async callStructured<T>(params: {
    purpose: string;
    promptVersion: string;
    systemPrompt: string;
    userPrompt: string;
    jsonSchemaName: string;
    jsonSchema: Record<string, unknown>;
    zodSchema: z.ZodType<T>;
    cachePayload: unknown;
    planId?: string | null | undefined;
    temperature?: number | undefined;
    extraValidate?: ((val: T) => string | null) | undefined;
  }): Promise<LlmCallResult<T>> {
    const startMs = Date.now();
    const cacheKey = crypto
      .createHash("sha256")
      .update(
        `${this.config.model}|${params.promptVersion}|${params.purpose}|${canonicalStringify(params.cachePayload)}`
      )
      .digest("hex");

    if (this.config.mode === "off") {
      return {
        ok: false,
        error: "LLM mode is off",
        cached: false,
        tokens_in: 0,
        tokens_out: 0,
        cost_inr: 0,
        seconds: 0,
      };
    }

    const cached = this.repo?.getLlmCache<unknown>(cacheKey);
    if (cached !== null && cached !== undefined) {
      const parsed = params.zodSchema.safeParse(cached);
      const extraErr = parsed.success && params.extraValidate ? params.extraValidate(parsed.data) : null;
      if (parsed.success && !extraErr) {
        return {
          ok: true,
          data: parsed.data,
          cached: true,
          tokens_in: 0,
          tokens_out: 0,
          cost_inr: 0,
          seconds: Number(((Date.now() - startMs) / 1000).toFixed(4)),
        };
      }
    }

    if (this.config.mode === "replay") {
      return {
        ok: false,
        error: "Cache miss in replay mode",
        cached: false,
        tokens_in: 0,
        tokens_out: 0,
        cost_inr: 0,
        seconds: Number(((Date.now() - startMs) / 1000).toFixed(4)),
      };
    }

    // Live mode: execute calls sequentially (Section 15)
    return this.enqueue(async () => {
      let totalTokensIn = 0;
      let totalTokensOut = 0;
      const messages: Array<{ role: "system" | "user" | "assistant"; content: string }> = [
        { role: "system", content: params.systemPrompt },
        { role: "user", content: params.userPrompt },
      ];

      // Up to 2 attempts for validation retry (initial + 1 retry)
      for (let valAttempt = 0; valAttempt < 2; valAttempt++) {
        let transportRes: LlmTransportResponse | null = null;
        let lastErr: string = "Unknown LLM error";

        // Up to 3 attempts for HTTP 429 (initial + 2 retries)
        for (let rateAttempt = 0; rateAttempt < 3; rateAttempt++) {
          try {
            transportRes = await this.transport({
              model: this.config.model,
              reasoning_effort: this.config.reasoning_effort,
              temperature: params.temperature ?? 0,
              messages,
              jsonSchemaName: params.jsonSchemaName,
              jsonSchema: params.jsonSchema,
              timeoutMs: this.config.timeout_s * 1000,
            });
            break;
          } catch (err) {
            const retryMs = extractRetryAfterMs(err);
            lastErr = err instanceof Error ? err.message : String(err);
            if (retryMs !== null && rateAttempt < 2) {
              await sleep(retryMs);
              continue;
            }
            const seconds = Number(((Date.now() - startMs) / 1000).toFixed(4));
            const costInr = this.computeCostInr(totalTokensIn, totalTokensOut);
            this.repo?.logLlmCall({
              plan_id: params.planId ?? null,
              purpose: params.purpose,
              tokens_in: totalTokensIn,
              tokens_out: totalTokensOut,
              cost_inr: costInr,
              seconds,
            });
            return {
              ok: false,
              error: lastErr,
              cached: false,
              tokens_in: totalTokensIn,
              tokens_out: totalTokensOut,
              cost_inr: costInr,
              seconds,
            };
          }
        }

        if (!transportRes) break;
        totalTokensIn += transportRes.tokens_in;
        totalTokensOut += transportRes.tokens_out;

        let parsedJson: unknown;
        try {
          parsedJson = JSON.parse(transportRes.content);
        } catch (err) {
          const msg = err instanceof Error ? err.message : "Invalid JSON";
          if (valAttempt === 0) {
            messages.push({ role: "assistant", content: transportRes.content });
            messages.push({ role: "user", content: `Your JSON failed to parse (${msg}). Return valid JSON matching the schema.` });
            continue;
          }
          break;
        }

        const zodRes = params.zodSchema.safeParse(parsedJson);
        if (!zodRes.success) {
          const msg = zodRes.error.issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; ");
          if (valAttempt === 0) {
            messages.push({ role: "assistant", content: transportRes.content });
            messages.push({ role: "user", content: `Validation error: ${msg}. Fix and return valid JSON.` });
            continue;
          }
          break;
        }

        const extraErr = params.extraValidate ? params.extraValidate(zodRes.data) : null;
        if (extraErr) {
          if (valAttempt === 0) {
            messages.push({ role: "assistant", content: transportRes.content });
            messages.push({ role: "user", content: `Constraint error: ${extraErr}. Fix and return valid JSON.` });
            continue;
          }
          break;
        }

        const seconds = Number(((Date.now() - startMs) / 1000).toFixed(4));
        const costInr = this.computeCostInr(totalTokensIn, totalTokensOut);
        this.repo?.setLlmCache(cacheKey, params.purpose, zodRes.data);
        this.repo?.logLlmCall({
          plan_id: params.planId ?? null,
          purpose: params.purpose,
          tokens_in: totalTokensIn,
          tokens_out: totalTokensOut,
          cost_inr: costInr,
          seconds,
        });

        return {
          ok: true,
          data: zodRes.data,
          cached: false,
          tokens_in: totalTokensIn,
          tokens_out: totalTokensOut,
          cost_inr: costInr,
          seconds,
        };
      }

      const seconds = Number(((Date.now() - startMs) / 1000).toFixed(4));
      const costInr = this.computeCostInr(totalTokensIn, totalTokensOut);
      this.repo?.logLlmCall({
        plan_id: params.planId ?? null,
        purpose: params.purpose,
        tokens_in: totalTokensIn,
        tokens_out: totalTokensOut,
        cost_inr: costInr,
        seconds,
      });
      return {
        ok: false,
        error: "Structured output failed validation after retry",
        cached: false,
        tokens_in: totalTokensIn,
        tokens_out: totalTokensOut,
        cost_inr: costInr,
        seconds,
      };
    });
  }
}