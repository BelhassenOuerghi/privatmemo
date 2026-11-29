import { clamp01, combineScore, cosine, DEFAULT_WEIGHTS, recency, type ScoreWeights } from './scoring';
import type { Memory } from './types';

export interface ScoredMemory {
  memory: Memory;
  relevance: number;
  recency: number;
  importance: number;
  score: number;
}

export interface RetrieveOptions {
  now: number;
  /** Maximum number of memories to return. */
  k?: number;
  weights?: ScoreWeights;
  /**
   * Memories less similar to the query than this are never returned, however recent or important.
   * Required, because the right value depends on the embedder: pass its `calibration.minRelevance`.
   */
  minRelevance: number;
  /** Only memories embedded by this model are comparable with the query vector. */
  model?: string;
}

/**
 * Rank memories for a query. Relevance decides whether a memory is eligible at
 * all; recency and importance then decide the order among eligible ones.
 */
export function retrieve(
  queryVector: readonly number[],
  memories: readonly Memory[],
  options: RetrieveOptions,
): ScoredMemory[] {
  const { now, k = 4, weights = DEFAULT_WEIGHTS, minRelevance, model } = options;
  const scored: ScoredMemory[] = [];

  for (const memory of memories) {
    if (memory.status !== 'active' || !memory.embedding) continue;
    if (model && memory.embedding.model !== model) continue;

    const relevance = clamp01(cosine(queryVector, memory.embedding.vector));
    if (relevance < minRelevance) continue;

    const rec = recency(memory, now);
    const importance = clamp01(memory.importance);
    scored.push({
      memory,
      relevance,
      recency: rec,
      importance,
      score: combineScore({ relevance, recency: rec, importance }, weights),
    });
  }

  scored.sort((a, b) => b.score - a.score || b.relevance - a.relevance);
  return scored.slice(0, Math.max(0, Math.floor(k)));
}

/** Returns copies of the recalled memories with their recall statistics updated. */
export function markRecalled(memories: readonly Memory[], now: number): Memory[] {
  return memories.map((memory) => ({
    ...memory,
    recallCount: memory.recallCount + 1,
    lastRecalledAt: now,
  }));
}
