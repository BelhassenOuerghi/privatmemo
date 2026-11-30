import { tokenize } from '@privatmemo/core';
import { bm25Scores, standardised } from '../benchmark/retrievers';
import type { MessagePair } from './measure';

/** The ways of ordering the memories for a message that are compared. */
export const ORDERS = ['model', 'words', 'added'] as const;
export type Order = (typeof ORDERS)[number];

/** One memory as a candidate for one message, with each way of scoring it. */
export interface Candidate {
  memory: string;
  relevant: boolean;
  /** Nobody could say with confidence whether this memory bears on the message. */
  ambiguous: boolean;
  scores: Record<Order, number>;
}

/** One message with the memories it could be given. */
export interface Asked {
  message: string;
  /** True when the message asks for the memory itself. */
  direct: boolean;
  candidates: Candidate[];
}

/**
 * Every message with its candidate memories, each scored three ways: by the embedder's
 * similarity (the score the pairs carry), by BM25 on the words, and by the two standardised
 * over the candidates and added with equal weights, as in the benchmark.
 *
 * `pairs` holds every message against every memory. Pairs that nobody could label with
 * confidence are left out unless asked for, as they are in every other rule of the
 * calibration: they would otherwise compete as irrelevant memories. Messages are told apart by
 * their text.
 */
export function ask(pairs: readonly MessagePair[], options: { withAmbiguous?: boolean } = {}): Asked[] {
  const byMessage = new Map<string, MessagePair[]>();
  for (const pair of pairs) {
    if (options.withAmbiguous || !pair.ambiguous) {
      byMessage.set(pair.message, [...(byMessage.get(pair.message) ?? []), pair]);
    }
  }
  return [...byMessage].map(([message, kept]) => {
    const model = kept.map((pair) => pair.score);
    const words = bm25Scores(
      kept.map((pair) => tokenize(pair.memory)),
      tokenize(message),
    );
    const [modelZ, wordsZ] = [standardised(model), standardised(words)];
    return {
      message,
      direct: kept.some((pair) => pair.direct),
      candidates: kept.map((pair, index) => ({
        memory: pair.memory,
        relevant: pair.positive,
        ambiguous: pair.ambiguous,
        scores: {
          model: model[index] ?? 0,
          words: words[index] ?? 0,
          added: (modelZ[index] ?? 0) + (wordsZ[index] ?? 0),
        },
      })),
    };
  });
}

/** The chance that an item is among the first k, given how many score higher and how many score the same. */
export function chanceInTop(higher: number, tied: number, k: number): number {
  return Math.min(1, Math.max(0, (k - higher) / (tied + 1)));
}

/**
 * How many of a message's relevant memories an order puts among the first k. Memories with the
 * same score share the places they tie for, so the count can have a fraction. At k = 1 it is
 * the chance that the first memory is a relevant one.
 */
export function relevantInTop(asked: Asked, order: Order, k: number): number {
  const scores = asked.candidates.map((candidate) => candidate.scores[order]);
  return asked.candidates.reduce((sum, candidate, index) => {
    if (!candidate.relevant) return sum;
    const mine = scores[index] ?? 0;
    const higher = scores.filter((score) => score > mine).length;
    const tied = scores.filter((score) => score === mine).length - 1;
    return sum + chanceInTop(higher, tied, k);
  }, 0);
}

/** The rules for what is handed over that are compared. */
export const RULES = ['floor', 'floor or a shared word'] as const;
export type Rule = (typeof RULES)[number];

/**
 * What a rule hands over for a message: the memories it lets through, best first, cut at k.
 *
 * `floor` is the app's gate: a memory needs a similarity of at least `floor`. What passes is
 * ordered here by similarity; the app's own order also has recency and importance in it, which
 * these sentences do not have. `floor or a shared word` is not in the app. It also lets a
 * memory through when it shares a word with the message, a word being what the app's tokenizer
 * keeps: stemmed, and not a stop word. It orders by the two scores added. The order matters
 * only where more than k memories are let through.
 */
export function handedOver(asked: Asked, rule: Rule, floor: number, k: number): Candidate[] {
  const order: Order = rule === 'floor' ? 'model' : 'added';
  return asked.candidates
    .map((candidate, index) => ({ candidate, index }))
    .filter(
      ({ candidate }) =>
        candidate.scores.model >= floor || (rule === 'floor or a shared word' && candidate.scores.words > 0),
    )
    .sort((a, b) => b.candidate.scores[order] - a.candidate.scores[order] || a.index - b.index)
    .slice(0, k)
    .map(({ candidate }) => candidate);
}
