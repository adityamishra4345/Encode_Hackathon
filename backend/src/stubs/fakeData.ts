import type { CreatorRecord, PostRecord } from "../core/schemas.js";
import { createSeededRng, uniform } from "../core/random.js";
import { addDays } from "../core/snapshot.js";

const BANDS: Array<{ min: number; max: number; baseViews: number }> = [
  { min: 2000, max: 9500, baseViews: 2500 },
  { min: 12000, max: 48000, baseViews: 12000 },
  { min: 55000, max: 240000, baseViews: 45000 },
  { min: 260000, max: 950000, baseViews: 140000 },
  { min: 1050000, max: 3500000, baseViews: 380000 },
];

const SAMPLE_TOPICS = [
  "skincare routine",
  "daily sunscreen review",
  "budget gaming headset",
  "tech unboxing",
  "high protein snack",
  "home workout",
  "outdoor travel vlog",
  "beauty essentials",
];

export function generateFakeData(options?: {
  numCreators?: number;
  postsPerCreator?: number;
  collectionDate?: string;
  seed?: number;
}): { creators: CreatorRecord[]; posts: PostRecord[]; collectionDate: string } {
  const numCreators = options?.numCreators ?? 300;
  const postsPerCreator = options?.postsPerCreator ?? 60;
  const collectionDate = options?.collectionDate ?? "2026-12-01";
  const rng = createSeededRng("fake_data", options?.seed ?? 42);

  const startDate = addDays(collectionDate, -425); // ~14 months
  const creators: CreatorRecord[] = [];
  const posts: PostRecord[] = [];

  for (let i = 0; i < numCreators; i++) {
    const band = BANDS[i % BANDS.length]!;
    const creatorId = `c_${String(i + 1).padStart(3, "0")}`;
    const followers = Math.round(uniform(rng, band.min, band.max));

    creators.push({
      creator_id: creatorId,
      name: `Creator ${i + 1}`,
      followers,
    });

    const primaryTopic = SAMPLE_TOPICS[i % SAMPLE_TOPICS.length]!;
    for (let p = 0; p < postsPerCreator; p++) {
      // Spread 60 posts across ~420 days (~every 7 days)
      const dayOffset = Math.min(420, Math.round((p / postsPerCreator) * 420 + uniform(rng, 0, 5)));
      const publishedAt = addDays(startDate, dayOffset);
      const multiplier = Math.exp(uniform(rng, -0.5, 0.5));
      const views = Math.max(100, Math.round(band.baseViews * multiplier));

      posts.push({
        post_id: `p_${String(i + 1).padStart(3, "0")}_${String(p + 1).padStart(2, "0")}`,
        creator_id: creatorId,
        published_at: publishedAt,
        title: `${primaryTopic} episode ${p + 1}`,
        views,
        collected_at: collectionDate,
      });
    }
  }

  return { creators, posts, collectionDate };
}