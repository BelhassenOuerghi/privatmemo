import type { Memory } from './types';

const DAY_MS = 86_400_000;

export interface ScoreWeights {
  relevance: number;
  recency: number;
  importance: number;
}

/**
 * Hand-set starting weights. Stage 3 of the roadmap replaces them with weights
 * learned from benchmark data; until then they are a documented baseline.
 */
export const DEFAULT_WEIGHTS: ScoreWeights = { relevance: 0.5, recency: 0.2, importance: 0.3 };

/** Cosine similarity. Returns 0 for empty, mismatched or zero-length vectors. */
export function cosine(a: readonly number[], b: readonly number[]): number {
  if (a.length === 0 || a.length !== b.length) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i] ?? 0;
    const y = b[i] ?? 0;
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / Math.sqrt(normA * normB);
}

function ageInDays(memory: Pick<Memory, 'createdAt' | 'lastRecalledAt'>, now: number): number {
  const last = memory.lastRecalledAt ?? memory.createdAt;
  return Math.max(0, now - last) / DAY_MS;
}

/**
 * 1 for something learned or recalled just now, halving every `halfLifeDays`.
 * Used as the recency term when ranking memories for a reply.
 */
export function recency(
  memory: Pick<Memory, 'createdAt' | 'lastRecalledAt'>,
  now: number,
  halfLifeDays = 30,
): number {
  return 0.5 ** (ageInDays(memory, now) / halfLifeDays);
}

/**
 * How firmly a memory is still held, 0..1. Each recall lengthens the half-life,
 * and important memories fade more slowly, so things that keep being useful stay
 * and things mentioned once in passing drift away.
 */
export function retention(
  memory: Pick<Memory, 'createdAt' | 'lastRecalledAt' | 'recallCount' | 'importance'>,
  now: number,
  baseHalfLifeDays = 14,
): number {
  const halfLife = baseHalfLifeDays * (1 + memory.recallCount) * (0.5 + memory.importance);
  return 0.5 ** (ageInDays(memory, now) / halfLife);
}

/** A memory is "fading" when it is still active but retention has dropped below the threshold. */
export function isFading(memory: Memory, now: number, threshold = 0.25): boolean {
  return memory.status === 'active' && retention(memory, now) < threshold;
}

export function combineScore(
  parts: { relevance: number; recency: number; importance: number },
  weights: ScoreWeights = DEFAULT_WEIGHTS,
): number {
  return (
    weights.relevance * parts.relevance +
    weights.recency * parts.recency +
    weights.importance * parts.importance
  );
}

export function clamp01(value: number): number {
  if (Number.isNaN(value)) return 0;
  return Math.min(1, Math.max(0, value));
}
