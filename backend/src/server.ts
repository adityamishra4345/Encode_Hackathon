import crypto from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import Fastify, { type FastifyInstance } from "fastify";
import cors from "@fastify/cors";
import { ZodError } from "zod";
import { loadConfig, type AppConfig } from "./core/config.js";
import { loadCsvDataset } from "./core/data.js";
import { runPlan } from "./core/pipeline.js";
import {
  ApproveRequestSchema,
  CreatePlanRequestSchema,
  MessageRequestSchema,
  ParseBriefRequestSchema,
  type CreatorRecord,
  type ErrorCode,
  type PostRecord,
} from "./core/schemas.js";
import {
  NotFoundError,
  PlanRepository,
  VersionConflictError,
} from "./db/repo.js";
import { handlePlanMessage } from "./llm/answer.js";
import { parseBrief } from "./llm/brief.js";
import { LlmClient } from "./llm/groq.js";
import { getHighs, InfeasiblePlanError } from "./planner/solver.js";
import { generateFakeData } from "./stubs/fakeData.js";

export interface AppContext {
  config: AppConfig;
  configHash: string;
  repo: PlanRepository;
  llm?: LlmClient | undefined;
  creators: CreatorRecord[];
  posts: PostRecord[];
  singleCollectionDate: boolean;
  useStubs: boolean;
  bridgeUrl: string;
}

function sendError(
  reply: { status: (code: number) => { send: (body: unknown) => unknown } },
  httpStatus: number,
  code: ErrorCode,
  message: string
) {
  return reply.status(httpStatus).send({ error: { code, message } });
}

export async function buildApp(ctx: AppContext): Promise<FastifyInstance> {
  // Preload HiGHS WASM once at startup
  await getHighs();

  const app = Fastify({ logger: false });

  const allowedOrigins = (
    process.env.FRONTEND_ORIGIN ??
    process.env.CORS_ORIGIN ??
    "http://localhost:5173,http://127.0.0.1:5173"
  )
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  await app.register(cors, {
    origin: allowedOrigins,
    methods: ["GET", "POST", "OPTIONS"],
    allowedHeaders: ["Content-Type", "Authorization"],
  });

  app.setErrorHandler((err, _req, reply) => {
    if (err instanceof ZodError) {
      const msg = err.issues.map((i) => `${i.path.join(".")}: ${i.message}`).join("; ");
      return sendError(reply, 400, "BAD_REQUEST", msg);
    }
    if (err instanceof NotFoundError) {
      return sendError(reply, 404, "NOT_FOUND", err.message);
    }
    if (err instanceof VersionConflictError) {
      return sendError(reply, 409, "OLD_VERSION", err.message);
    }
    if (err instanceof InfeasiblePlanError) {
      return sendError(reply, 422, "NO_VALID_PLAN", err.message);
    }
    const message = err instanceof Error ? err.message : "Internal server error";
    return sendError(reply, 500, "INTERNAL", message);
  });

  app.get("/api/v1/health", async () => {
    return { status: "ok" };
  });

  app.get("/api/v1/meta", async () => {
    return {
      creators_count: ctx.creators.length,
      posts_count: ctx.posts.length,
      use_stubs: ctx.useStubs,
      eval_dates: [
        "2026-10-02",
        "2026-10-09",
        "2026-10-16",
        "2026-10-23",
        "2026-10-30",
      ],
    };
  });

  app.post("/api/v1/briefs/parse", async (req, reply) => {
    const body = ParseBriefRequestSchema.parse(req.body);
    const { brief } = await parseBrief({
      text: body.text,
      config: ctx.config,
      llm: ctx.llm,
    });
    return reply.status(200).send(brief);
  });

  app.post("/api/v1/plans", async (req, reply) => {
    const body = CreatePlanRequestSchema.parse(req.body);

    const { plan, dataHash } = await runPlan({
      brief: body.brief,
      asOf: body.as_of,
      creators: ctx.creators,
      posts: ctx.posts,
      singleCollectionDate: ctx.singleCollectionDate,
      config: ctx.config,
      useStubs: ctx.useStubs,
      bridgeUrl: ctx.bridgeUrl,
      repo: ctx.repo,
      llm: ctx.llm,
    });

    ctx.repo.savePlanVersion({
      plan,
      dataHash,
      configHash: ctx.configHash,
    });

    ctx.repo.saveLlmDecisions(
      plan.plan_id,
      plan.version,
      plan.disagreements.map((d) => ({
        creator_id: d.creator_id,
        decision: d.decision,
        why: d.why,
      }))
    );

    return reply.status(200).send(plan);
  });

  app.get<{ Params: { plan_id: string } }>("/api/v1/plans/:plan_id", async (req, reply) => {
    const plan = ctx.repo.getLatestPlan(req.params.plan_id);
    if (!plan) {
      throw new NotFoundError(`Plan ${req.params.plan_id} not found.`);
    }
    return reply.status(200).send(plan);
  });

  app.post<{ Params: { plan_id: string } }>(
    "/api/v1/plans/:plan_id/messages",
    async (req, reply) => {
      const body = MessageRequestSchema.parse(req.body);
      const res = await handlePlanMessage({
        planId: req.params.plan_id,
        message: body.message,
        version: body.version,
        ctx,
      });
      return reply.status(200).send(res);
    }
  );

  app.post<{ Params: { plan_id: string } }>(
    "/api/v1/plans/:plan_id/approve",
    async (req, reply) => {
      const body = ApproveRequestSchema.parse(req.body);
      const approved = ctx.repo.approvePlan(
        req.params.plan_id,
        body.version,
        body.approved_by
      );
      return reply.status(200).send(approved);
    }
  );

  return app;
}

async function startServer() {
  const config = loadConfig();
  const configHash = crypto
    .createHash("sha256")
    .update(JSON.stringify(config))
    .digest("hex");

  const useStubs = (process.env.USE_STUBS ?? "false").toLowerCase() === "true";
  const bridgeUrl = process.env.BRIDGE_URL ?? "http://127.0.0.1:8001";
  const dbPath = process.env.DB_PATH ?? "./spend_it_right.db";
  const repo = new PlanRepository(dbPath);
  const llm = new LlmClient({ config: config.llm, repo });

  let creators: CreatorRecord[];
  let posts: PostRecord[];
  let singleCollectionDate: boolean;

  if (useStubs) {
    const fake = generateFakeData();
    creators = fake.creators;
    posts = fake.posts;
    singleCollectionDate = true;
  } else {
    const dataDir = path.resolve(process.cwd(), process.env.DATA_DIR ?? "../data/processed");
    const reportDir = path.resolve(process.cwd(), process.env.REPORT_DIR ?? "../report");
    const loaded = loadCsvDataset({
      creatorsCsvPath: path.join(dataDir, "creators.csv"),
      postsCsvPath: path.join(dataDir, "posts.csv"),
      timezone: config.timezone,
      collectionDateConfig: config.collection_date,
      dropsOutputPath: path.join(reportDir, "data_drops.json"),
    });
    creators = loaded.creators;
    posts = loaded.posts;
    singleCollectionDate = loaded.singleCollectionDate;
  }

  const app = await buildApp({
    config,
    configHash,
    repo,
    llm,
    creators,
    posts,
    singleCollectionDate,
    useStubs,
    bridgeUrl,
  });

  const port = Number(process.env.PORT ?? 8000);
  const host = process.env.HOST ?? "0.0.0.0";
  await app.listen({ port, host });
  console.log(`Spend It Right backend listening on http://${host}:${port} (stubs=${useStubs})`);
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  startServer().catch((err) => {
    console.error("Startup failed:", err);
    process.exit(1);
  });
}