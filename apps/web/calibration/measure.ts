import { cosine } from '@privatmemo/core';
import type { Scored } from './analysis';

/** The labelled sentences in `pairs.json`. */
export interface Dataset {
  /** Memories as the app stores them, by a short key. */
  memories: Record<string, string>;
  /** Messages, each with the memories a companion should recall for it. */
  messages: { text: string; relevant: string[]; ambiguous: string[] }[];
  /** Messages that change something known, each with the memory it replaces. */
  updates: { text: string; replaces: string; ambiguous: string[] }[];
  /** Two statements that say the same thing, different things, opposite things, or the same words in another order. */
  statements: { a: string; b: string; kind: 'same' | 'different' | 'negation' | 'reordered' }[];
}

export interface MessagePair extends Scored {
  message: string;
  memory: string;
}

export interface StatementPair {
  a: string;
  b: string;
  kind: Dataset['statements'][number]['kind'];
  score: number;
}

export interface Measured {
  /** Every message against every memory, except the pairs marked ambiguous. */
  recall: MessagePair[];
  /** Every update against every memory; the positive is the memory it replaces. */
  related: MessagePair[];
  statements: StatementPair[];
}

type Embed = (texts: string[]) => Promise<number[][]>;

async function against(
  embed: Embed,
  memories: Record<string, string>,
  messages: { text: string; positive: string[]; ambiguous: string[] }[],
): Promise<MessagePair[]> {
  const keys = Object.keys(memories);
  const memoryVectors = await embed(keys.map((key) => memories[key] as string));
  const messageVectors = await embed(messages.map((message) => message.text));
  const pairs: MessagePair[] = [];
  messages.forEach((message, m) => {
    keys.forEach((key, k) => {
      const positive = message.positive.includes(key);
      // A pair nobody could label with confidence says nothing about a cut-off, so it is left out.
      if (!positive && message.ambiguous.includes(key)) return;
      pairs.push({
        message: message.text,
        memory: memories[key] as string,
        positive,
        score: cosine(messageVectors[m] ?? [], memoryVectors[k] ?? []),
      });
    });
  });
  return pairs;
}

export async function measure(embed: Embed, data: Dataset): Promise<Measured> {
  const recall = await against(
    embed,
    data.memories,
    data.messages.map((message) => ({
      text: message.text,
      positive: message.relevant,
      ambiguous: message.ambiguous,
    })),
  );
  const related = await against(
    embed,
    data.memories,
    data.updates.map((update) => ({
      text: update.text,
      positive: [update.replaces],
      ambiguous: update.ambiguous,
    })),
  );
  const first = await embed(data.statements.map((pair) => pair.a));
  const second = await embed(data.statements.map((pair) => pair.b));
  const statements = data.statements.map((pair, index) => ({
    ...pair,
    score: cosine(first[index] ?? [], second[index] ?? []),
  }));
  return { recall, related, statements };
}

/** The statement pairs the duplicate cut-off is chosen on: same meaning against different meaning. */
export function duplicatePairs(statements: readonly StatementPair[]): Scored[] {
  return statements
    .filter((pair) => pair.kind === 'same' || pair.kind === 'different')
    .map((pair) => ({ score: pair.score, positive: pair.kind === 'same' }));
}
