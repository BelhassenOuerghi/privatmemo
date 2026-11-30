import { describe, expect, it } from 'vitest';
import {
  chooseDuplicate,
  chooseMinRelevance,
  chooseRelated,
  grid,
  leaveOneOut,
  quality,
  type Scored,
  summarize,
} from '../calibration/analysis';
import { duplicatePairs, labelled, type MessagePair } from '../calibration/measure';
import { chanceInTop, foundAt, place } from '../calibration/ranking';

const pair = (score: number, positive: boolean): Scored => ({ score, positive });

describe('the rules that choose the cut-offs', () => {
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

  describe('recall gate', () => {
    it('takes the highest cut-off among those that are as good as the best', () => {
      // Clean separation between 0.15 and 0.55: every cut-off in between is perfect.
      const pairs = [pair(0.55, true), pair(0.6, true), pair(0.15, false), pair(0.1, false)];
      expect(chooseMinRelevance(pairs)).toBe(0.55);
    });

    it('treats F1 values within the tolerance as equally good, instead of following the last digit', () => {
      // Fifty relevant pairs well above the noise, and one at 0.27. Dropping that one costs
      // F1 a hundredth: 0.25 is "better" than 0.30, by an amount this little data cannot support.
      const pairs = [
        ...Array.from({ length: 50 }, () => pair(0.5, true)),
        pair(0.27, true),
        pair(0.1, false),
      ];
      expect(quality(pairs, 0.25).f1).toBeGreaterThan(quality(pairs, 0.3).f1);
      expect(quality(pairs, 0.25).f1 - quality(pairs, 0.3).f1).toBeLessThan(0.02);
      expect(chooseMinRelevance(pairs)).toBe(0.5);
    });

    it('does not climb past a cut-off where F1 really drops', () => {
      // Half of the relevant pairs sit at 0.32: going above them loses far more than the tolerance.
      const pairs = [
        ...Array.from({ length: 5 }, () => pair(0.5, true)),
        ...Array.from({ length: 5 }, () => pair(0.32, true)),
        pair(0.1, false),
      ];
      expect(chooseMinRelevance(pairs)).toBe(0.3);
    });
  });

  describe('related', () => {
    it('takes the highest cut-off that still reaches nine in ten replaced memories', () => {
      const targets = [
        0.9, 0.8, 0.7, 0.6, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.45, 0.12,
      ];
      // 19 of 20 are at 0.45 or above, and 18 of 19 still are when one of them is left out.
      expect(chooseRelated(targets.map((score) => pair(score, true)))).toBe(0.45);
    });

    it('does not rest on a single example that sits just above the line', () => {
      // Exactly 18 of 20 reach 0.30. Leave one of those out and it is 17 of 19, under nine in ten.
      const targets = [...Array.from({ length: 18 }, () => 0.31), 0.27, 0.12].map((score) =>
        pair(score, true),
      );
      expect(quality(targets, 0.3).recall).toBe(0.9);
      expect(chooseRelated(targets)).toBe(0.25);
    });

    it('falls back to the lowest cut-off when nothing reaches the target', () => {
      expect(chooseRelated([pair(0.01, true)])).toBe(0.1);
    });
  });

  describe('duplicates', () => {
    it('sits just above the most similar pair of different statements, plus the margin', () => {
      const pairs = [pair(0.97, true), pair(0.85, true), pair(0.866, false), pair(0.5, false)];
      // 0.87 is the first cut-off that merges no different pair; the margin makes it 0.89.
      expect(chooseDuplicate(pairs)).toBe(0.89);
    });

    it('uses the strictest cut-off when different statements score as high as anything', () => {
      expect(chooseDuplicate([pair(0.995, false), pair(0.9, true)])).toBe(0.99);
      // Close to the top also ends there: the margin never goes past the strictest value.
      expect(chooseDuplicate([pair(0.972, false), pair(0.95, true)])).toBe(0.99);
    });

    it('is chosen on same against different; a denial with "not" is left to the engine', () => {
      const scored = duplicatePairs([
        { a: 'x', b: 'y', kind: 'same', score: 0.9 },
        { a: 'x', b: 'y', kind: 'different', score: 0.7 },
        { a: 'x', b: 'y', kind: 'different', note: 'a day', score: 0.94 },
        { a: 'x', b: 'y', kind: 'negation', score: 0.95 },
      ]);
      expect(scored).toEqual([
        { score: 0.9, positive: true },
        { score: 0.7, positive: false },
        { score: 0.94, positive: false },
      ]);
    });
  });

  it('shows how much a choice depends on single messages', () => {
    const messagePair = (message: string, score: number, positive: boolean): MessagePair => ({
      message,
      memory: 'm',
      direct: false,
      score,
      positive,
      ambiguous: false,
    });
    // Without message c, the noise at 0.45 is gone and a much lower cut-off becomes as good.
    const pairs = [
      messagePair('a', 0.6, true),
      messagePair('b', 0.6, true),
      messagePair('c', 0.6, true),
      messagePair('c', 0.45, false),
      messagePair('d', 0.6, true),
    ];
    const runs = leaveOneOut(pairs, (item) => item.message, chooseMinRelevance);
    expect([...runs.values()].reduce((sum, n) => sum + n, 0)).toBe(4);
    expect(runs.get(0.6)).toBe(4);
  });

  it('leaves pairs that could not be labelled out of every rule', () => {
    const pairs: MessagePair[] = [
      { message: 'a', memory: 'm', direct: false, score: 0.5, positive: true, ambiguous: false },
      { message: 'a', memory: 'n', direct: false, score: 0.4, positive: false, ambiguous: true },
    ];
    expect(labelled(pairs)).toHaveLength(1);
  });

  it('summarises a list of scores', () => {
    expect(summarize([0.3, 0.1, 0.2])).toMatchObject({ n: 3, min: 0.1, median: 0.2, max: 0.3 });
    expect(summarize([]).n).toBe(0);
  });
});

describe('the order of memories for a message', () => {
  const candidate = (
    message: string,
    memory: string,
    score: number,
    positive: boolean,
    direct = false,
  ): MessagePair => ({ message, memory, score, positive, direct, ambiguous: false });

  it('shares the places among memories with the same score', () => {
    // Nothing higher and nothing tied: first. Two higher: third, so not in the top 2.
    expect(chanceInTop(0, 0, 1)).toBe(1);
    expect(chanceInTop(2, 0, 2)).toBe(0);
    expect(chanceInTop(2, 0, 3)).toBe(1);
    // Tied with three others for the first four places: one chance in four of being first, sure of the top 4.
    expect(chanceInTop(0, 3, 1)).toBe(0.25);
    expect(chanceInTop(0, 3, 4)).toBe(1);
    // One higher, tied with one other for places two and three: half a chance of the top 2.
    expect(chanceInTop(1, 1, 2)).toBe(0.5);
  });

  it('orders by the embedder, by the words, and by both added, and says where the relevant memory lands', () => {
    // The embedder prefers the wrong memory by a little; the words of the message are in the right one only.
    const pairs = [
      candidate('where is my cat', 'Has a dog called Rex', 0.5, false),
      candidate('where is my cat', 'The cat is called Miso', 0.45, true),
      candidate('where is my cat', 'Lives in Lisbon', 0.1, false),
      candidate('where is my cat', 'Works as a nurse', 0.05, false),
    ];
    const [placed] = place(pairs);
    expect(placed).toMatchObject({
      message: 'where is my cat',
      memory: 'The cat is called Miso',
      direct: false,
    });
    expect(placed?.found.model(1)).toBe(0);
    expect(placed?.found.model(2)).toBe(1);
    expect(placed?.found.words(1)).toBe(1);
    // Added, the clear lead by words outweighs the small lead of the other by the embedder.
    expect(placed?.found.added(1)).toBe(1);
    expect(foundAt(place(pairs), 'model', 1)).toBe(0);
    expect(foundAt(place(pairs), 'added', 1)).toBe(1);
  });

  it('gives word matching a share of the places when no memory has a word of the message', () => {
    const pairs = [
      candidate('what should a doctor like me read', 'Works as a physician', 0.6, true),
      candidate('what should a doctor like me read', 'Lives in Lisbon', 0.2, false),
      candidate('what should a doctor like me read', 'Is vegetarian', 0.1, false),
      candidate('what should a doctor like me read', 'Plays the cello', 0.0, false),
    ];
    const [placed] = place(pairs);
    // All four tie at zero by words: one chance in four of the first place, one in two of the top 2.
    expect(placed?.found.words(1)).toBe(0.25);
    expect(placed?.found.words(2)).toBe(0.5);
    // Words that say nothing leave the embedder's order as it is.
    expect(placed?.found.model(1)).toBe(1);
    expect(placed?.found.added(1)).toBe(1);
  });

  it('counts every relevant memory of a message, and keeps messages apart', () => {
    const pairs = [
      candidate('first', 'a', 0.9, true),
      candidate('first', 'b', 0.8, true),
      candidate('first', 'c', 0.1, false),
      candidate('second', 'a', 0.1, false, true),
      candidate('second', 'b', 0.2, false, true),
      candidate('second', 'c', 0.7, true, true),
    ];
    const placed = place(pairs);
    expect(placed.map((item) => [item.message, item.memory, item.direct])).toEqual([
      ['first', 'a', false],
      ['first', 'b', false],
      ['second', 'c', true],
    ]);
    expect(foundAt(placed, 'model', 1)).toBe(2);
    expect(foundAt(placed, 'model', 2)).toBe(3);
    expect(
      foundAt(
        placed.filter((item) => item.direct),
        'model',
        1,
      ),
    ).toBe(1);
  });
});
