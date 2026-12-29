import fs from "node:fs";
import type { CreatorRecord, PostRecord, SplitDates } from "./schemas.js";
import { createSeededRng } from "./random.js";

export function addDays(isoDate: string, days: number): string {
  const d = new Date(`${isoDate}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

export function diffDays(dateA: string, dateB: string): number {
  const msA = new Date(`${dateA}T00:00:00Z`).getTime();
  const msB = new Date(`${dateB}T00:00:00Z`).getTime();
  return Math.round((msA - msB) / 86_400_000);
}

export function snapshot(
  posts: PostRecord[],
  asOf: string,
  singleCollectionDate: boolean
): PostRecord[] {
  const sevenDaysBefore = addDays(asOf, -7);
  const result: PostRecord[] = [];

  for (const post of posts) {
    if (post.published_at >= asOf) {
      continue;
    }

    const maskViews = singleCollectionDate
      ? post.published_at > sevenDaysBefore
      : post.collected_at >= asOf;

    result.push({
      ...post,
      views: maskViews ? Number.NaN : post.views,
    });
  }

  return result;
}

export function computeSplits(options: {
  posts: PostRecord[];
  creators: CreatorRecord[];
  singleCollectionDate: boolean;
  collectionDate: string;
  splitsJsonPath?: string;
}): SplitDates {
  if (options.splitsJsonPath && fs.existsSync(options.splitsJsonPath)) {
    return JSON.parse(fs.readFileSync(options.splitsJsonPath, "utf8")) as SplitDates;
  }

  let dataEnd: string;
  if (options.singleCollectionDate) {
    dataEnd = addDays(options.collectionDate, -30);
  } else {
    const lastPostDate = options.posts.reduce(
      (max, p) => (p.published_at > max ? p.published_at : max),
      "1970-01-01"
    );
    dataEnd = addDays(lastPostDate, 1);
  }

  const testStart = addDays(dataEnd, -56);
  const tuneStart = addDays(testStart, -56);

  const seed = 42;
  const rng = createSeededRng("unseen_split", seed);
  const sortedIds = options.creators.map((c) => c.creator_id).sort();
  // Fisher-Yates shuffle with deterministic RNG
  for (let i = sortedIds.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = sortedIds[i]!;
    sortedIds[i] = sortedIds[j]!;
    sortedIds[j] = tmp;
  }
  const unseenCount = Math.max(1, Math.round(sortedIds.length * 0.1));
  const unseen_creator_ids = sortedIds.slice(0, unseenCount).sort();

  return {
    test_start: testStart,
    tune_start: tuneStart,
    data_end: dataEnd,
    unseen_creator_ids,
    seed,
  };
}