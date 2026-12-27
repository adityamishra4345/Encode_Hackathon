import fs from "node:fs";
import path from "node:path";
import { parse } from "csv-parse/sync";
import type { CreatorRecord, PostRecord } from "./schemas.js";

const NULL_TOKENS = new Set(["", "null", "none", "nan"]);

export interface DataDropStats {
  creators_bad_id: number;
  creators_bad_followers: number;
  creators_duplicate_id: number;
  creators_fallback_name: number;
  posts_bad_id: number;
  posts_bad_creator_id: number;
  posts_unknown_creator: number;
  posts_duplicate_id: number;
  posts_bad_published_at: number;
  posts_bad_views: number;
  posts_bad_title_nulled: number;
  posts_bad_collected_at_fallback: number;
  posts_after_collected_at: number;
}

export interface LoadedDataset {
  creators: CreatorRecord[];
  posts: PostRecord[];
  drops: DataDropStats;
  singleCollectionDate: boolean;
  collectionDate: string;
}

function isBadString(raw: unknown): boolean {
  if (raw === null || raw === undefined) return true;
  const s = String(raw).trim();
  if (NULL_TOKENS.has(s.toLowerCase())) return true;
  if (s === "0") return true;
  return false;
}

function parsePositiveNumber(raw: unknown): number | null {
  if (raw === null || raw === undefined) return null;
  const s = String(raw).trim();
  if (NULL_TOKENS.has(s.toLowerCase())) return null;
  const n = Number(s);
  if (!Number.isFinite(n) || n <= 0) return null;
  return n;
}

export function normalizeDateToTimezone(raw: unknown, timezone: string): string | null {
  if (raw === null || raw === undefined) return null;
  const s = String(raw).trim();
  if (NULL_TOKENS.has(s.toLowerCase()) || s === "0") return null;

  // If already plain YYYY-MM-DD, keep as-is after verifying validity
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) {
    const d = new Date(`${s}T00:00:00Z`);
    if (Number.isNaN(d.getTime())) return null;
    return s;
  }

  const parsed = new Date(s);
  if (Number.isNaN(parsed.getTime())) return null;

  // en-CA formats deterministically as YYYY-MM-DD
  return new Intl.DateTimeFormat("en-CA", {
    timeZone: timezone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
  }).format(parsed);
}

export function cleanDataset(
  rawCreators: Record<string, string>[],
  rawPosts: Record<string, string>[],
  options: {
    timezone: string;
    collectionDateConfig: string | null;
    dropsOutputPath?: string | null | undefined;
  }
): LoadedDataset {
  const drops: DataDropStats = {
    creators_bad_id: 0,
    creators_bad_followers: 0,
    creators_duplicate_id: 0,
    creators_fallback_name: 0,
    posts_bad_id: 0,
    posts_bad_creator_id: 0,
    posts_unknown_creator: 0,
    posts_duplicate_id: 0,
    posts_bad_published_at: 0,
    posts_bad_views: 0,
    posts_bad_title_nulled: 0,
    posts_bad_collected_at_fallback: 0,
    posts_after_collected_at: 0,
  };

  // 1. Clean creators
  const validCreatorIds = new Set<string>();
  const creators: CreatorRecord[] = [];

  for (const row of rawCreators) {
    if (isBadString(row.creator_id)) {
      drops.creators_bad_id++;
      continue;
    }
    const creatorId = String(row.creator_id).trim();
    if (validCreatorIds.has(creatorId)) {
      drops.creators_duplicate_id++;
      continue;
    }
    const followers = parsePositiveNumber(row.followers);
    if (followers === null) {
      drops.creators_bad_followers++;
      continue;
    }

    let name: string;
    if (isBadString(row.name)) {
      name = creatorId;
      drops.creators_fallback_name++;
    } else {
      name = String(row.name).trim();
    }

    validCreatorIds.add(creatorId);
    creators.push({
      creator_id: creatorId,
      name,
      followers: Math.round(followers),
    });
  }

  // 2. Determine fallback collection_date (config or max valid collected_at)
  let inferredMaxCollected: string | null = null;
  for (const row of rawPosts) {
    const norm = normalizeDateToTimezone(row.collected_at, options.timezone);
    if (norm && (!inferredMaxCollected || norm > inferredMaxCollected)) {
      inferredMaxCollected = norm;
    }
  }
  const fallbackCollectionDate = options.collectionDateConfig ?? inferredMaxCollected;

  // 3. Clean posts
  const seenPostIds = new Set<string>();
  const posts: PostRecord[] = [];
  const distinctCollectionDates = new Set<string>();

  for (const row of rawPosts) {
    if (isBadString(row.post_id)) {
      drops.posts_bad_id++;
      continue;
    }
    const postId = String(row.post_id).trim();
    if (seenPostIds.has(postId)) {
      drops.posts_duplicate_id++;
      continue;
    }

    if (isBadString(row.creator_id)) {
      drops.posts_bad_creator_id++;
      continue;
    }
    const creatorId = String(row.creator_id).trim();
    if (!validCreatorIds.has(creatorId)) {
      drops.posts_unknown_creator++;
      continue;
    }

    const publishedAt = normalizeDateToTimezone(row.published_at, options.timezone);
    if (!publishedAt) {
      drops.posts_bad_published_at++;
      continue;
    }

    const views = parsePositiveNumber(row.views);
    if (views === null) {
      drops.posts_bad_views++;
      continue;
    }

    let collectedAt = normalizeDateToTimezone(row.collected_at, options.timezone);
    if (!collectedAt) {
      if (!fallbackCollectionDate) {
        drops.posts_bad_collected_at_fallback++;
        continue;
      }
      collectedAt = fallbackCollectionDate;
      drops.posts_bad_collected_at_fallback++;
    }

    if (publishedAt > collectedAt) {
      drops.posts_after_collected_at++;
      continue;
    }

    let title: string | null;
    if (isBadString(row.title)) {
      title = null;
      drops.posts_bad_title_nulled++;
    } else {
      title = String(row.title).trim();
    }

    seenPostIds.add(postId);
    distinctCollectionDates.add(collectedAt);
    posts.push({
      post_id: postId,
      creator_id: creatorId,
      published_at: publishedAt,
      title,
      views: Math.round(views),
      collected_at: collectedAt,
    });
  }

  const singleCollectionDate = distinctCollectionDates.size <= 1;
  const collectionDate =
    options.collectionDateConfig ??
    Array.from(distinctCollectionDates).sort().at(-1) ??
    new Date().toISOString().slice(0, 10);

  if (options.dropsOutputPath) {
    fs.mkdirSync(path.dirname(options.dropsOutputPath), { recursive: true });
    fs.writeFileSync(options.dropsOutputPath, JSON.stringify(drops, null, 2), "utf8");
  }

  return { creators, posts, drops, singleCollectionDate, collectionDate };
}

export function loadCsvDataset(options: {
  creatorsCsvPath: string;
  postsCsvPath: string;
  timezone: string;
  collectionDateConfig: string | null;
  dropsOutputPath?: string | null | undefined;
}): LoadedDataset {
  const creatorsRaw = parse(fs.readFileSync(options.creatorsCsvPath, "utf8"), {
    columns: true,
    skip_empty_lines: true,
    cast: false,
  }) as Record<string, string>[];

  const postsRaw = parse(fs.readFileSync(options.postsCsvPath, "utf8"), {
    columns: true,
    skip_empty_lines: true,
    cast: false,
  }) as Record<string, string>[];

  return cleanDataset(creatorsRaw, postsRaw, {
    timezone: options.timezone,
    collectionDateConfig: options.collectionDateConfig,
    dropsOutputPath: options.dropsOutputPath,
  });
}