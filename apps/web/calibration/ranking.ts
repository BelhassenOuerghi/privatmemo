import { tokenize } from '@privatmemo/core';
import { bm25Scores, standardised } from '../benchmark/retrievers';
import type { MessagePair } from './measure';

/** The ways of ordering the memories for a message that are compared. */
export const METHODS = ['model', 'words', 'added'] as const;
export type Method = (typeof METHODS)[number];

/** One relevant memory of one message, and how each method places it. */
export interface Placed {
  message: string;
  memory: string;
  /** True when the message asks for the memory itself. */
  direct: boolean;
  /**
   * By method and cut: the chance that the memory is among the first k. It is 0 or 1 unless
   * other memories have the same score, in which case they share the places they tie for.
   */
  found: Record<Method, (k: number) => number>;
}

/** The chance that an item is among the first k, given how many score higher and how many score the same. */
export function chanceInTop(higher: number, tied: number, k: number): number {
  return Math.min(1, Math.max(0, (k - higher) / (tied + 1)));
}

/**
 * Ranks the memories for every message three ways and says where each relevant memory lands:
 * by the embedder's similarity (the score the pairs carry), by BM25 on the words, and by the two
 * standardised and added, as in the benchmark. `pairs` holds every message against every memory.
 */
export function place(pairs: readonly MessagePair[]): Placed[] {
  const byMessage = new Map<string, MessagePair[]>();
  for (const pair of pairs) byMessage.set(pair.message, [...(byMessage.get(pair.message) ?? []), pair]);

  const placed: Placed[] = [];
  for (const [message, candidates] of byMessage) {
    const model = candidates.map((pair) => pair.score);
    const words = bm25Scores(
      candidates.map((pair) => tokenize(pair.memory)),
      tokenize(message),
    );
    const added = standardised(model).map((value, index) => value + (standardised(words)[index] ?? 0));
    const scores: Record<Method, number[]> = { model, words, added };
    for (const [index, pair] of candidates.entries()) {
      if (!pair.positive) continue;
      const found = {} as Placed['found'];
      for (const method of METHODS) {
        const mine = scores[method][index] ?? 0;
        const higher = scores[method].filter((score) => score > mine).length;
        const tied = scores[method].filter((score) => score === mine).length - 1;
        found[method] = (k) => chanceInTop(higher, tied, k);
      }
      placed.push({ message, memory: pair.memory, direct: pair.direct, found });
    }
  }
  return placed;
}

/** Of the relevant memories given, how many each method puts among the first k. Ties count in part. */
export function foundAt(placed: readonly Placed[], method: Method, k: number): number {
  return placed.reduce((sum, item) => sum + item.found[method](k), 0);
}
