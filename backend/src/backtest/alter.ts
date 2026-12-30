import { createSeededRng } from "../core/random.js";
import type { PostRecord, TopicMapRow } from "../core/schemas.js";
import { addDays, diffDays } from "../core/snapshot.js";

export type AlterationType = "spike" | "gap" | "topic_swap";

export interface AlterationResult {
  posts: PostRecord[];
  alteredCreators: Map<string, AlterationType>;
}

function getCreatorTopics(
  creatorPosts: PostRecord[],
  topicsByPost: Map<string, string[]>
): Set<string> {
  const topics = new Set<string>();
  for (const p of creatorPosts) {
    const tids = topicsByPost.get(p.post_id);
    if (tids) {
      for (const t of tids) topics.add(t);
    } else if (p.title) {
      // Fallback keyword signature if topicMap is not provided
      const firstWord = p.title.toLowerCase().trim().split(/\s+/)[0];
      if (firstWord) topics.add(firstWord);
    }
  }
  return topics;
}

function setsDisjoint(a: Set<string>, b: Set<string>): boolean {
  for (const item of a) {
    if (b.has(item)) return false;
  }
  return true;
}

export function alterPostsBeforeDate(options: {
  posts: PostRecord[];
  eligibleCreatorIds: string[];
  asOf: string;
  topicMap?: TopicMapRow[] | null | undefined;
  seed?: number | undefined;
}): AlterationResult {
  const seed = options.seed ?? 42;
  const rng = createSeededRng("alter_creators", options.asOf, seed);

  const sortedEligible = [...new Set(options.eligibleCreatorIds)].sort();
  if (sortedEligible.length === 0) {
    return { posts: options.posts.map((p) => ({ ...p })), alteredCreators: new Map() };
  }

  // Deterministic Fisher-Yates shuffle
  const shuffled = [...sortedEligible];
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = shuffled[i]!;
    shuffled[i] = shuffled[j]!;
    shuffled[j] = tmp;
  }

  const alterCount = Math.max(1, Math.round(sortedEligible.length * 0.2));
  const selectedIds = shuffled.slice(0, alterCount);

  const alteredCreators = new Map<string, AlterationType>();
  const types: AlterationType[] = ["spike", "gap", "topic_swap"];
  for (let i = 0; i < selectedIds.length; i++) {
    alteredCreators.set(selectedIds[i]!, types[i % 3]!);
  }

  // Index pre-asOf posts by creator
  const preByCreator = new Map<string, PostRecord[]>();
  for (const p of options.posts) {
    if (p.published_at >= options.asOf) continue;
    const list = preByCreator.get(p.creator_id) ?? [];
    list.push(p);
    preByCreator.set(p.creator_id, list);
  }
  for (const list of preByCreator.values()) {
    list.sort(
      (a, b) =>
        a.published_at.localeCompare(b.published_at) ||
        a.post_id.localeCompare(b.post_id)
    );
  }

  const topicsByPost = new Map<string, string[]>();
  if (options.topicMap) {
    for (const tm of options.topicMap) {
      const list = topicsByPost.get(tm.post_id) ?? [];
      list.push(tm.topic_id);
      topicsByPost.set(tm.post_id, list);
    }
  }

  const allCreatorIds = Array.from(preByCreator.keys()).sort();
  const creatorTopicsCache = new Map<string, Set<string>>();
  for (const cid of allCreatorIds) {
    creatorTopicsCache.set(
      cid,
      getCreatorTopics(preByCreator.get(cid) ?? [], topicsByPost)
    );
  }

  const postsToDelete = new Set<string>();
  const viewsOverride = new Map<string, number>();
  const titleOverride = new Map<string, string | null>();

  for (const [cid, type] of alteredCreators.entries()) {
    const cPosts = preByCreator.get(cid) ?? [];
    if (cPosts.length === 0) continue;

    const cRng = createSeededRng("alter_op", cid, options.asOf, seed);

    if (type === "spike") {
      // Find all 14-day windows starting at a post date that contain >= 2 posts
      const candidateWindows: PostRecord[][] = [];
      for (let i = 0; i < cPosts.length; i++) {
        const start = cPosts[i]!.published_at;
        const end = addDays(start, 14);
        const inWin = cPosts.filter(
          (p) => p.published_at >= start && p.published_at < end
        );
        if (inWin.length >= 2) {
          candidateWindows.push(inWin);
        }
      }

      const chosen =
        candidateWindows.length > 0
          ? candidateWindows[Math.floor(cRng() * candidateWindows.length)]!
          : cPosts.slice(-Math.min(2, cPosts.length));

      for (const p of chosen) {
        if (Number.isFinite(p.views)) {
          viewsOverride.set(p.post_id, Math.round(p.views * 5));
        }
      }
    } else if (type === "gap") {
      const firstDate = cPosts[0]!.published_at;
      const lastDate = cPosts[cPosts.length - 1]!.published_at;
      const spanDays = Math.max(1, diffDays(lastDate, firstDate));
      const gapLen = Math.max(1, Math.round(spanDays / 3));
      const maxStartOffset = Math.max(0, spanDays - gapLen);
      const startOffset = Math.floor(cRng() * (maxStartOffset + 1));
      const gapStart = addDays(firstDate, startOffset);
      const gapEnd = addDays(gapStart, gapLen);

      for (const p of cPosts) {
        if (p.published_at >= gapStart && p.published_at <= gapEnd) {
          postsToDelete.add(p.post_id);
        }
      }
    } else if (type === "topic_swap") {
      const targetTopics = creatorTopicsCache.get(cid) ?? new Set<string>();
      const validDonors = allCreatorIds.filter((otherId) => {
        if (otherId === cid) return false;
        const donorPosts = preByCreator.get(otherId) ?? [];
        if (donorPosts.length < 5) return false;
        const donorTopics = creatorTopicsCache.get(otherId) ?? new Set<string>();
        return setsDisjoint(targetTopics, donorTopics);
      });

      const fallbackDonors =
        validDonors.length > 0
          ? validDonors
          : allCreatorIds.filter(
              (otherId) =>
                otherId !== cid && (preByCreator.get(otherId)?.length ?? 0) >= 5
            );

      if (fallbackDonors.length > 0) {
        const donorId =
          fallbackDonors[Math.floor(cRng() * fallbackDonors.length)]!;
        const donorLast5 = (preByCreator.get(donorId) ?? []).slice(-5);
        const targetLast5 = cPosts.slice(-Math.min(5, cPosts.length));

        for (let k = 0; k < targetLast5.length; k++) {
          const targetPost = targetLast5[k]!;
          const donorPost = donorLast5[k % donorLast5.length]!;
          titleOverride.set(targetPost.post_id, donorPost.title);
          viewsOverride.set(targetPost.post_id, donorPost.views);
        }
      }
    }
  }

  const alteredPosts: PostRecord[] = [];
  for (const p of options.posts) {
    // Strictly never touch posts on or after asOf
    if (p.published_at >= options.asOf) {
      alteredPosts.push({ ...p });
      continue;
    }
    if (postsToDelete.has(p.post_id)) {
      continue;
    }
    alteredPosts.push({
      ...p,
      title: titleOverride.has(p.post_id) ? titleOverride.get(p.post_id)! : p.title,
      views: viewsOverride.has(p.post_id) ? viewsOverride.get(p.post_id)! : p.views,
    });
  }

  return { posts: alteredPosts, alteredCreators };
}