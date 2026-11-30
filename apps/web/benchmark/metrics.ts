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

/**
 * The same question for units that each stand for some turns, as an extracted statement stands
 * for the turns it was taken from: are the turns that hold the answer among those of the top k units?
 */
export function outcomeAtCovering(
  ranking: readonly string[],
  covers: ReadonlyMap<string, readonly string[]>,
  evidence: readonly string[],
  k: number,
): Outcome {
  const reached = new Set(ranking.slice(0, k).flatMap((id) => covers.get(id) ?? []));
  const found = evidence.filter((id) => reached.has(id)).length;
  return { any: found > 0, all: evidence.length > 0 && found === evidence.length };
}

/**
 * A third way of asking, which needs no list of answering turns: is every word of the answer
 * somewhere in the texts of the top k units? `wordsOf` gives the words of each unit's text.
 * It is crude both ways. A paraphrase of the answer does not count, and a longer text holds
 * more words. With no words to look for, the answer is no.
 */
export function wordsAt(
  ranking: readonly string[],
  wordsOf: ReadonlyMap<string, ReadonlySet<string>>,
  words: readonly string[],
  k: number,
): boolean {
  if (words.length === 0) return false;
  const top = ranking.slice(0, k).map((id) => wordsOf.get(id));
  return words.every((word) => top.some((text) => text?.has(word)));
}

/**
 * The fewest units that between them stand for every turn of the evidence, or Infinity when some
 * turn of the evidence is stood for by none. No ranking can answer the question with fewer.
 */
export function fewestToCover(
  covers: ReadonlyMap<string, readonly string[]>,
  evidence: readonly string[],
): number {
  const wanted = [...new Set(evidence)];
  if (wanted.length === 0) return Number.POSITIVE_INFINITY;
  // What each unit contributes, as a set of positions in the evidence; units that add the same are one.
  const contributions = new Set<bigint>();
  for (const turns of covers.values()) {
    let bits = 0n;
    for (const [position, id] of wanted.entries()) if (turns.includes(id)) bits |= 1n << BigInt(position);
    if (bits !== 0n) contributions.add(bits);
  }
  const everything = (1n << BigInt(wanted.length)) - 1n;
  let union = 0n;
  for (const bits of contributions) union |= bits;
  if (union !== everything) return Number.POSITIVE_INFINITY;
  // A unit whose turns another unit has too is never needed.
  const useful = [...contributions].filter(
    (bits) => ![...contributions].some((other) => other !== bits && (other & bits) === bits),
  );
  // The usual shape: every unit stands for turns no other stands for. Then all of them are needed.
  const disjoint = useful.every((bits, index) =>
    useful.every((other, at) => at <= index || (bits & other) === 0n),
  );
  if (disjoint) return useful.length;
  // Otherwise breadth first over what can be covered with one unit, with two, and so on. This
  // grows fast with the number of overlapping units; the evidence here has at most 19 turns.
  let reached = new Set<bigint>([0n]);
  for (let count = 1; count <= wanted.length; count += 1) {
    const next = new Set<bigint>();
    for (const covered of reached) for (const bits of useful) next.add(covered | bits);
    if (next.has(everything)) return count;
    reached = next;
  }
  return Number.POSITIVE_INFINITY;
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

/** 97.5% points of Student's t for 1 to 30 degrees of freedom. */
const T_975 = [
  12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.16, 2.145, 2.131,
  2.12, 2.11, 2.101, 2.093, 2.086, 2.08, 2.074, 2.069, 2.064, 2.06, 2.056, 2.052, 2.048, 2.045, 2.042,
];
/** The 97.5% point of Student's t. Beyond 30 degrees of freedom a standard approximation is used. */
export function tQuantile(degreesOfFreedom: number): number {
  if (degreesOfFreedom < 1) return Number.NaN;
  return T_975[degreesOfFreedom - 1] ?? 1.96 + 2.4 / degreesOfFreedom;
}

/** Per conversation: the sum of the values and how many there are. */
function clusters(values: readonly number[], groups: readonly string[]): { sum: number; count: number }[] {
  const byGroup = new Map<string, { sum: number; count: number }>();
  values.forEach((value, index) => {
    const key = groups[index] ?? '';
    const group = byGroup.get(key) ?? { sum: 0, count: 0 };
    group.sum += value;
    group.count += 1;
    byGroup.set(key, group);
  });
  return [...byGroup.values()];
}

/**
 * A 95% interval for the mean of `values` that takes the conversations as the units.
 *
 * The questions of this benchmark come from ten conversations, and questions about the same
 * conversation succeed or fail together more than questions about different ones. Treating
 * them as independent would make the interval far too narrow. Here the mean is a ratio of
 * sums over conversations, its variance comes from how the conversations differ from it
 * (the linearised estimator), and the interval uses Student's t with one degree of freedom
 * fewer than there are conversations. With ten conversations this covers close to the
 * nominal 95%, where a percentile bootstrap over ten clusters covers about 90%.
 */
export function clusterInterval(values: readonly number[], groups: readonly string[]): Interval {
  const units = clusters(values, groups);
  const total = units.reduce((sum, unit) => sum + unit.count, 0);
  const mean = units.reduce((sum, unit) => sum + unit.sum, 0) / Math.max(1, total);
  if (units.length < 2) return { mean, low: Number.NaN, high: Number.NaN };

  const squares = units.reduce((sum, unit) => sum + (unit.sum - mean * unit.count) ** 2, 0);
  const variance = ((units.length / (units.length - 1)) * squares) / total ** 2;
  const half = tQuantile(units.length - 1) * Math.sqrt(variance);
  return { mean, low: mean - half, high: mean + half };
}

const percentile = (sorted: readonly number[], share: number) =>
  sorted[Math.min(sorted.length - 1, Math.max(0, Math.floor(share * sorted.length)))] as number;

/**
 * A 95% percentile bootstrap interval for the same mean, resampling whole conversations. It
 * is the more common choice and is kept for comparison: with as few as ten clusters it is
 * known to come out too narrow, which is why `clusterInterval` is the one the report uses.
 */
export function clusterBootstrap(
  values: readonly number[],
  groups: readonly string[],
  options: { resamples?: number; seed?: number } = {},
): Interval {
  const { resamples = 2000, seed = 1 } = options;
  const mean = values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
  const units = clusters(values, groups);
  if (units.length < 2) return { mean, low: Number.NaN, high: Number.NaN };

  const random = seeded(seed);
  const means: number[] = [];
  for (let run = 0; run < resamples; run++) {
    let sum = 0;
    let count = 0;
    for (let draw = 0; draw < units.length; draw++) {
      const cluster = units[Math.floor(random() * units.length)] as { sum: number; count: number };
      sum += cluster.sum;
      count += cluster.count;
    }
    means.push(sum / count);
  }
  means.sort((a, b) => a - b);
  return { mean, low: percentile(means, 0.025), high: percentile(means, 0.975) };
}

/**
 * The same interval for the difference between two methods on the same questions. The
 * difference is taken question by question first, so what the questions have in common
 * cancels out and the interval is much narrower than the two separate ones would suggest.
 */
export function pairedDifference(
  a: readonly number[],
  b: readonly number[],
  groups: readonly string[],
): Interval {
  return clusterInterval(
    a.map((value, index) => value - (b[index] ?? 0)),
    groups,
  );
}
