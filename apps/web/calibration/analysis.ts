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
/**
 * F1 values this close to the best count as equally good. The labelled set is far too small
 * to tell them apart, so the choice among them is made by preference, not by the last digit.
 */
export const F1_TOLERANCE = 0.02;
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
 * Recall gate: of the cut-offs whose F1 is within `F1_TOLERANCE` of the best, the highest.
 * Highest, because an irrelevant memory in the prompt costs more than a missing one: it is
 * sent to a model provider for nothing, and it can mislead the reply.
 */
export function chooseMinRelevance(pairs: readonly Scored[], candidates = RELEVANCE_GRID): number {
  const scored = candidates.map((threshold) => quality(pairs, threshold));
  const best = Math.max(...scored.map((candidate) => candidate.f1));
  const good = scored.filter((candidate) => best - candidate.f1 <= F1_TOLERANCE);
  return Math.max(...good.map((candidate) => candidate.threshold));
}

/**
 * Related memories: the highest cut-off that offers the extractor the memory a message
 * replaces in at least 90% of cases, and still does when any one case is left out. Highest,
 * because every memory offered leaves the browser. The second condition keeps the choice from
 * resting on a single example that happens to sit just above the line.
 */
export function chooseRelated(pairs: readonly Scored[], candidates = RELEVANCE_GRID): number {
  const targets = pairs.filter((pair) => pair.positive);
  const reaches = (threshold: number) => {
    const found = targets.filter((pair) => pair.score >= threshold).length;
    if (found / Math.max(1, targets.length) < RELATED_RECALL_TARGET) return false;
    // Leaving out a case that was found is the least favourable way to leave one out.
    return targets.length < 2 || (found - 1) / (targets.length - 1) >= RELATED_RECALL_TARGET;
  };
  const reaching = candidates.filter(reaches);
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

/**
 * How much a choice depends on single examples: the rule is run again with each group left
 * out in turn (a group is everything that belongs to one message), and the choices are counted.
 */
export function leaveOneOut<T extends Scored>(
  pairs: readonly T[],
  groupOf: (pair: T) => string,
  choose: (pairs: readonly Scored[]) => number,
): Map<number, number> {
  const groups = [...new Set(pairs.map(groupOf))];
  const picks = new Map<number, number>();
  for (const left of groups) {
    const pick = choose(pairs.filter((pair) => groupOf(pair) !== left));
    picks.set(pick, (picks.get(pick) ?? 0) + 1);
  }
  return new Map([...picks].sort(([a], [b]) => a - b));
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
