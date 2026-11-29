/**
 * What is measured, and how sure the measurement is. Pure functions, so they can be tested
 * with made-up rankings.
 */

/** Whether one question was answered by a ranking, at one cut. */
export interface Outcome {
  /** At least one of the turns that hold the answer is in the top k. */
  any: boolean;
  /** All of them are. For a question that needs several turns, this is the one that counts. */
  all: boolean;
}

export function outcomeAt(ranking: readonly string[], evidence: readonly string[], k: number): Outcome {
  const top = new Set(ranking.slice(0, k));
  const found = evidence.filter((id) => top.has(id)).length;
  return { any: found > 0, all: evidence.length > 0 && found === evidence.length };
}

/** 1 over the position of the first turn that holds the answer; 0 if none is ranked. */
export function reciprocalRank(ranking: readonly string[], evidence: readonly string[]): number {
  const wanted = new Set(evidence);
  const position = ranking.findIndex((id) => wanted.has(id));
  return position === -1 ? 0 : 1 / (position + 1);
}

/** A small seeded random number generator (mulberry32), so every interval can be reproduced. */
export function seeded(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface Interval {
  mean: number;
  low: number;
  high: number;
}

const percentile = (sorted: readonly number[], share: number) =>
  sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(share * sorted.length)))] as number;

/**
 * A 95% bootstrap interval for the mean of `values`, resampling whole groups.
 *
 * The questions of this benchmark come from ten conversations, and questions about the same
 * conversation succeed or fail together more than questions about different ones. Resampling
 * single questions would treat them as independent and make the interval too narrow, so
 * conversations are resampled instead. `groups[i]` names the conversation of `values[i]`.
 */
export function clusterBootstrap(
  values: readonly number[],
  groups: readonly string[],
  options: { resamples?: number; seed?: number } = {},
): Interval {
  const { resamples = 2000, seed = 1 } = options;
  const mean = values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
  const byGroup = new Map<string, { sum: number; count: number }>();
  values.forEach((value, index) => {
    const key = groups[index] ?? '';
    const group = byGroup.get(key) ?? { sum: 0, count: 0 };
    group.sum += value;
    group.count += 1;
    byGroup.set(key, group);
  });
  const clusters = [...byGroup.values()];
  if (clusters.length < 2) return { mean, low: Number.NaN, high: Number.NaN };

  const random = seeded(seed);
  const means: number[] = [];
  for (let run = 0; run < resamples; run++) {
    let sum = 0;
    let count = 0;
    for (let draw = 0; draw < clusters.length; draw++) {
      const cluster = clusters[Math.floor(random() * clusters.length)] as { sum: number; count: number };
      sum += cluster.sum;
      count += cluster.count;
    }
    means.push(sum / count);
  }
  means.sort((a, b) => a - b);
  return { mean, low: percentile(means, 0.025), high: percentile(means, 0.975) };
}

/**
 * The same interval for the difference between two methods on the same questions. The two
 * are resampled together, so what the questions have in common cancels out.
 */
export function pairedDifference(
  a: readonly number[],
  b: readonly number[],
  groups: readonly string[],
  options: { resamples?: number; seed?: number } = {},
): Interval {
  return clusterBootstrap(
    a.map((value, index) => value - (b[index] ?? 0)),
    groups,
    options,
  );
}
