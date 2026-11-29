/**
 * How the similarity cut-offs are chosen. Pure functions over scores, so the rules can be
 * tested with made-up numbers and applied to any embedder.
 */

/** One comparison: how similar two texts were, and whether they should have matched. */
export interface Scored {
  score: number;
  positive: boolean;
}

export interface Quality {
  threshold: number;
  truePositives: number;
  falsePositives: number;
  falseNegatives: number;
  recall: number;
  precision: number;
  f1: number;
}

const round2 = (value: number) => Math.round(value * 100) / 100;

/** Thresholds from `from` to `to` inclusive, without floating-point drift. */
export function grid(from: number, to: number, step: number): number[] {
  const count = Math.round((to - from) / step);
  return Array.from({ length: count + 1 }, (_, index) => round2(from + index * step));
}

export const RELEVANCE_GRID = grid(0.1, 0.6, 0.05);
export const DUPLICATE_GRID = grid(0.8, 0.99, 0.01);
/** Added to the duplicate cut-off, because merging two different statements silently loses one of them. */
export const DUPLICATE_MARGIN = 0.02;
/** The share of replaced memories that must still reach the extractor. */
export const RELATED_RECALL_TARGET = 0.9;

export function quality(pairs: readonly Scored[], threshold: number): Quality {
  let truePositives = 0;
  let falsePositives = 0;
  let falseNegatives = 0;
  for (const pair of pairs) {
    const matched = pair.score >= threshold;
    if (matched && pair.positive) truePositives += 1;
    else if (matched) falsePositives += 1;
    else if (pair.positive) falseNegatives += 1;
  }
  const recall = truePositives / Math.max(1, truePositives + falseNegatives);
  // With nothing matched there is nothing wrong either, but also nothing found: F1 is 0 through recall.
  const precision =
    truePositives + falsePositives === 0 ? 1 : truePositives / (truePositives + falsePositives);
  const f1 = precision + recall === 0 ? 0 : (2 * precision * recall) / (precision + recall);
  return { threshold, truePositives, falsePositives, falseNegatives, recall, precision, f1 };
}

/**
 * Recall gate: the cut-off with the best F1. Of equally good ones the highest wins,
 * because an irrelevant memory in the prompt costs more than a missing one.
 */
export function chooseMinRelevance(pairs: readonly Scored[], candidates = RELEVANCE_GRID): number {
  let best = quality(pairs, candidates[0] as number);
  for (const threshold of candidates) {
    const current = quality(pairs, threshold);
    if (current.f1 >= best.f1) best = current;
  }
  return best.threshold;
}

/**
 * Related memories: the highest cut-off that still offers the extractor the memory a message
 * replaces in at least 90% of cases. Highest, because every memory offered leaves the browser.
 */
export function chooseRelated(pairs: readonly Scored[], candidates = RELEVANCE_GRID): number {
  const reaching = candidates.filter(
    (threshold) => quality(pairs, threshold).recall >= RELATED_RECALL_TARGET,
  );
  return reaching.length > 0 ? Math.max(...reaching) : Math.min(...candidates);
}

/**
 * Duplicates: the lowest cut-off at which no two different statements would be merged, plus a
 * margin. If no cut-off is safe, the highest one is used, which merges almost nothing.
 */
export function chooseDuplicate(pairs: readonly Scored[], candidates = DUPLICATE_GRID): number {
  const top = Math.max(...candidates);
  const safe = candidates.filter((threshold) => quality(pairs, threshold).falsePositives === 0);
  return safe.length > 0 ? Math.min(top, round2(Math.min(...safe) + DUPLICATE_MARGIN)) : top;
}

export interface Summary {
  n: number;
  min: number;
  median: number;
  p95: number;
  max: number;
}

export function summarize(scores: readonly number[]): Summary {
  if (scores.length === 0)
    return { n: 0, min: Number.NaN, median: Number.NaN, p95: Number.NaN, max: Number.NaN };
  const sorted = [...scores].sort((a, b) => a - b);
  const at = (share: number) =>
    sorted[Math.min(sorted.length - 1, Math.floor(share * sorted.length))] as number;
  return {
    n: sorted.length,
    min: sorted[0] as number,
    median: at(0.5),
    p95: at(0.95),
    max: sorted.at(-1) as number,
  };
}
