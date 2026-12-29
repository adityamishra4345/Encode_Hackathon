import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import Database from "better-sqlite3";
import type { Plan } from "../core/schemas.js";

export class VersionConflictError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "VersionConflictError";
  }
}

export class NotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NotFoundError";
  }
}

export class PlanRepository {
  readonly db: Database.Database;

  constructor(dbPath: string) {
    this.db = new Database(dbPath);
    this.db.pragma("journal_mode = WAL");
    const dir = path.dirname(fileURLToPath(import.meta.url));
    const schemaSql = fs.readFileSync(path.join(dir, "schema.sql"), "utf8");
    this.db.exec(schemaSql);
  }

  close(): void {
    this.db.close();
  }

  savePlanVersion(params: {
    plan: Plan;
    dataHash: string;
    configHash: string;
  }): void {
    const tx = this.db.transaction(() => {
      this.db
        .prepare(
          `INSERT INTO plans (
            plan_id, version, status, as_of, brief_json, plan_json,
            data_hash, config_hash, created_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`
        )
        .run(
          params.plan.plan_id,
          params.plan.version,
          params.plan.status,
          params.plan.as_of,
          JSON.stringify(params.plan.brief),
          JSON.stringify(params.plan),
          params.dataHash,
          params.configHash,
          new Date().toISOString()
        );
    });
    tx();
  }

  getLatestPlan(planId: string): Plan | null {
    const row = this.db
      .prepare(
        `SELECT plan_json FROM plans
         WHERE plan_id = ?
         ORDER BY version DESC
         LIMIT 1`
      )
      .get(planId) as { plan_json: string } | undefined;

    return row ? (JSON.parse(row.plan_json) as Plan) : null;
  }

  approvePlan(planId: string, version: number, approvedBy: string): Plan {
    const tx = this.db.transaction((): Plan => {
      const latest = this.getLatestPlan(planId);
      if (!latest) {
        throw new NotFoundError(`Plan ${planId} not found.`);
      }
      if (latest.version !== version) {
        throw new VersionConflictError(
          `Version ${version} is outdated; latest version is ${latest.version}.`
        );
      }
      if (latest.status === "approved") {
        return latest;
      }

      const updated: Plan = { ...latest, status: "approved" };
      this.db
        .prepare(
          `UPDATE plans
           SET status = 'approved', plan_json = ?, approved_by = ?, approved_at = ?
           WHERE plan_id = ? AND version = ?`
        )
        .run(
          JSON.stringify(updated),
          approvedBy,
          new Date().toISOString(),
          planId,
          version
        );
      return updated;
    });

    return tx();
  }

  getAgentCache<T>(cacheKey: string): T | null {
    const row = this.db
      .prepare(`SELECT output_json FROM agent_outputs WHERE cache_key = ?`)
      .get(cacheKey) as { output_json: string } | undefined;
    return row ? (JSON.parse(row.output_json) as T) : null;
  }

  setAgentCache(cacheKey: string, agent: string, output: unknown): void {
    this.db
      .prepare(
        `INSERT OR REPLACE INTO agent_outputs (cache_key, agent, output_json)
         VALUES (?, ?, ?)`
      )
      .run(cacheKey, agent, JSON.stringify(output));
  }

  getLlmCache<T>(cacheKey: string): T | null {
    const row = this.db
      .prepare(`SELECT response_json FROM llm_cache WHERE cache_key = ?`)
      .get(cacheKey) as { response_json: string } | undefined;
    return row ? (JSON.parse(row.response_json) as T) : null;
  }

  setLlmCache(cacheKey: string, purpose: string, response: unknown): void {
    this.db
      .prepare(
        `INSERT OR REPLACE INTO llm_cache (cache_key, purpose, response_json)
         VALUES (?, ?, ?)`
      )
      .run(cacheKey, purpose, JSON.stringify(response));
  }

  logLlmCall(entry: {
    plan_id: string | null;
    purpose: string;
    tokens_in: number;
    tokens_out: number;
    cost_inr: number;
    seconds: number;
  }): void {
    this.db
      .prepare(
        `INSERT INTO llm_calls (
          plan_id, purpose, tokens_in, tokens_out, cost_inr, seconds, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        entry.plan_id,
        entry.purpose,
        entry.tokens_in,
        entry.tokens_out,
        entry.cost_inr,
        entry.seconds,
        new Date().toISOString()
      );
  }

  saveLlmDecisions(
    planId: string,
    version: number,
    decisions: Array<{ creator_id: string; decision: string; why: string }>
  ): void {
    if (decisions.length === 0) return;
    const stmt = this.db.prepare(
      `INSERT INTO llm_decisions (plan_id, version, creator_id, decision, why)
       VALUES (?, ?, ?, ?, ?)`
    );
    const tx = this.db.transaction(() => {
      for (const d of decisions) {
        stmt.run(planId, version, d.creator_id, d.decision, d.why);
      }
    });
    tx();
  }
}