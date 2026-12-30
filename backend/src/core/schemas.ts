import { z } from "zod";

export const DateStringSchema = z.string().regex(/^\d{4}-\d{2}-\d{2}$/, "Date must be YYYY-MM-DD");

// --- API Contract Models (Section 3.2) ---

export const LimitsSchema = z.object({
  min_creators: z.number().int().min(0).default(4),
  max_mega_creators: z.number().int().min(0).default(2),
  max_posts_per_creator: z.number().int().min(1).default(3),
  max_share_per_creator: z.number().gt(0).lte(1).default(0.35),
});
export type Limits = z.infer<typeof LimitsSchema>;

export const BriefSchema = z.object({
  brand: z.string(),
  goal: z.string(),
  audience: z.string(),
  topics: z.array(z.string()),
  avoid: z.array(z.string()),
  budget_inr: z.number().int().positive(),
  limits: LimitsSchema,
  exclude_creator_ids: z.array(z.string()),
});
export type Brief = z.infer<typeof BriefSchema>;

export const RangeSchema = z.object({
  low: z.number().int(),
  mid: z.number().int(),
  high: z.number().int(),
});
export type Range = z.infer<typeof RangeSchema>;

export const EvidenceSchema = z.object({
  type: z.literal("post"),
  id: z.string(),
  note: z.string(),
});
export type Evidence = z.infer<typeof EvidenceSchema>;

export const CreatorPlanSchema = z.object({
  creator_id: z.string(),
  name: z.string(),
  followers: z.number().int(),
  posts: z.number().int().positive(),
  price_per_post_inr: z.number().int().positive(),
  amount_inr: z.number().int().positive(),
  usual_result: z.number().int(),
  expected: RangeSchema,
  trust: z.number().min(0).max(1).nullable(),
  flags: z.array(z.string()),
  reasons: z.array(z.string()),
  evidence: z.array(EvidenceSchema),
});
export type CreatorPlan = z.infer<typeof CreatorPlanSchema>;

export const RejectedSchema = z.object({
  creator_id: z.string(),
  name: z.string(),
  reason: z.string(),
  trust: z.number().min(0).max(1).nullable(),
});
export type Rejected = z.infer<typeof RejectedSchema>;

export const DisagreementDecisionSchema = z.enum([
  "rejected",
  "skipped",
  "one_post",
  "fewer_posts",
  "kept",
]);
export type DisagreementDecision = z.infer<typeof DisagreementDecisionSchema>;

export const DisagreementSchema = z.object({
  creator_id: z.string(),
  trend_scout: z.string(),
  influencer_intel: z.string(),
  campaign_auditor: z.string(),
  decision: DisagreementDecisionSchema,
  why: z.string(),
});
export type Disagreement = z.infer<typeof DisagreementSchema>;

export const PlanMetaSchema = z.object({
  llm_model: z.string(),
  llm_cost_inr: z.number(),
  seconds: z.number(),
});
export type PlanMeta = z.infer<typeof PlanMetaSchema>;

export const PlanSchema = z.object({
  plan_id: z.string(),
  version: z.number().int().positive(),
  status: z.enum(["draft", "approved"]),
  as_of: DateStringSchema,
  brief: BriefSchema,
  spent_inr: z.number().int().nonnegative(),
  total_expected: RangeSchema,
  creators: z.array(CreatorPlanSchema),
  rejected: z.array(RejectedSchema),
  disagreements: z.array(DisagreementSchema),
  would_change_if: z.array(z.string()),
  meta: PlanMetaSchema,
});
export type Plan = z.infer<typeof PlanSchema>;

export const ReplySchema = z.object({
  reply: z.string(),
  plan_changed: z.boolean(),
  changes: z.array(z.string()),
  plan: PlanSchema,
});
export type Reply = z.infer<typeof ReplySchema>;

export const ErrorCodeSchema = z.enum([
  "BAD_REQUEST",
  "NOT_FOUND",
  "OLD_VERSION",
  "NO_VALID_PLAN",
  "INTERNAL",
]);
export type ErrorCode = z.infer<typeof ErrorCodeSchema>;

export const ErrorResponseSchema = z.object({
  error: z.object({
    code: ErrorCodeSchema,
    message: z.string(),
  }),
});
export type ErrorResponse = z.infer<typeof ErrorResponseSchema>;

// --- API Request Schemas ---

export const ParseBriefRequestSchema = z.object({
  text: z.string().min(1),
});

export const CreatePlanRequestSchema = z.object({
  brief: BriefSchema,
  as_of: DateStringSchema,
});

export const MessageRequestSchema = z.object({
  message: z.string().min(1),
  version: z.number().int().positive(),
});

export const ApproveRequestSchema = z.object({
  version: z.number().int().positive(),
  approved_by: z.string().min(1),
});

// --- Bridge Agent Response Schemas (Section 4) ---

export const PredictionRowSchema = z.object({
  creator_id: z.string(),
  usual_result: z.number(),
  log_low: z.number(),
  log_mid: z.number(),
  log_high: z.number(),
  history_posts: z.number().int().nonnegative(),
});
export type PredictionRow = z.infer<typeof PredictionRowSchema>;

export const ForecastRowSchema = z.object({
  topic_id: z.string(),
  label: z.string(),
  growth: z.number(),
});
export type ForecastRow = z.infer<typeof ForecastRowSchema>;

export const TopicMapRowSchema = z.object({
  post_id: z.string(),
  topic_id: z.string(),
});
export type TopicMapRow = z.infer<typeof TopicMapRowSchema>;

export const AuditRowSchema = z.object({
  creator_id: z.string(),
  trust: z.number().min(0).max(1),
  flags: z.array(z.string()),
  evidence: z.array(EvidenceSchema),
});
export type AuditRow = z.infer<typeof AuditRowSchema>;

export const FitRowSchema = z.object({
  creator_id: z.string(),
  fits: z.boolean(),
  reason: z.string(),
});
export type FitRow = z.infer<typeof FitRowSchema>;

// --- Internal Cleaned Data Models ---

export interface CreatorRecord {
  creator_id: string;
  name: string;
  followers: number;
}

export interface PostRecord {
  post_id: string;
  creator_id: string;
  published_at: string; // YYYY-MM-DD in configured timezone
  title: string | null; // null if original title was bad
  views: number;        // integer >= 1, or NaN after snapshot cutoff
  collected_at: string; // YYYY-MM-DD in configured timezone
}

export interface SplitDates {
  test_start: string;
  tune_start: string;
  data_end: string;
  unseen_creator_ids: string[];
  seed: number;
}