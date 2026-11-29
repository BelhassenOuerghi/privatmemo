import { describe, expect, it } from 'vitest';
import {
  chooseDuplicate,
  chooseMinRelevance,
  chooseRelated,
  grid,
  quality,
  type Scored,
  summarize,
} from '../calibration/analysis';
import { duplicatePairs } from '../calibration/measure';

describe('the rules that choose the cut-offs', () => {
  const pair = (score: number, positive: boolean): Scored => ({ score, positive });

  it('builds a grid without floating-point drift', () => {
    expect(grid(0.1, 0.3, 0.05)).toEqual([0.1, 0.15, 0.2, 0.25, 0.3]);
  });

  it('counts matches at a threshold', () => {
    const pairs = [pair(0.9, true), pair(0.4, true), pair(0.6, false), pair(0.1, false)];
    expect(quality(pairs, 0.5)).toMatchObject({
      truePositives: 1,
      falsePositives: 1,
      falseNegatives: 1,
      recall: 0.5,
      precision: 0.5,
      f1: 0.5,
    });
  });

  it('scores a threshold that matches nothing as zero, not as perfect', () => {
    expect(quality([pair(0.2, true)], 0.5).f1).toBe(0);
  });

  it('recall gate: best F1, and the higher cut-off when two are equally good', () => {
    // Clean separation between 0.2 and 0.5: every cut-off in between is perfect.
    const pairs = [pair(0.55, true), pair(0.6, true), pair(0.15, false), pair(0.1, false)];
    expect(chooseMinRelevance(pairs)).toBe(0.55);
    // One positive below the noise: it is better to lose it than to let the noise in.
    expect(chooseMinRelevance([...pairs, pair(0.12, true), pair(0.3, false), pair(0.3, false)])).toBe(0.55);
  });

  it('related: the highest cut-off that still reaches nine in ten replaced memories', () => {
    const targets = [0.9, 0.8, 0.7, 0.6, 0.5, 0.5, 0.5, 0.45, 0.42, 0.12].map((score) => pair(score, true));
    // Nine of ten are at 0.42 or above, so 0.40 is the highest grid value that reaches 90%.
    expect(chooseRelated([...targets, pair(0.3, false)])).toBe(0.4);
    // If nothing reaches the target, the lowest cut-off is the best that can be done.
    expect(chooseRelated([pair(0.01, true)])).toBe(0.1);
  });

  it('duplicates: just above the most similar pair of different statements, plus the margin', () => {
    const pairs = [pair(0.97, true), pair(0.85, true), pair(0.866, false), pair(0.5, false)];
    // 0.87 is the first cut-off that merges no different pair; the margin makes it 0.89.
    expect(chooseDuplicate(pairs)).toBe(0.89);
    // Different statements that score as high as anything: no cut-off is safe, so use the strictest.
    expect(chooseDuplicate([pair(0.995, false), pair(0.9, true)])).toBe(0.99);
  });

  it('chooses the duplicate cut-off on same against different only', () => {
    const scored = duplicatePairs([
      { a: 'x', b: 'y', kind: 'same', score: 0.9 },
      { a: 'x', b: 'y', kind: 'different', score: 0.7 },
      { a: 'x', b: 'y', kind: 'negation', score: 0.95 },
      { a: 'x', b: 'y', kind: 'reordered', score: 0.99 },
    ]);
    expect(scored).toEqual([
      { score: 0.9, positive: true },
      { score: 0.7, positive: false },
    ]);
  });

  it('summarises a list of scores', () => {
    expect(summarize([0.3, 0.1, 0.2])).toMatchObject({ n: 3, min: 0.1, median: 0.2, max: 0.3 });
    expect(summarize([]).n).toBe(0);
  });
});
