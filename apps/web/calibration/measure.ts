import { cosine } from '@privatmemo/core';
import type { Scored } from './analysis';

/** The labelled sentences in `pairs.json`. */
export interface Dataset {
  /** Memories as the app stores them, by a short key. */
  memories: Record<string, string>;
  /**
   * Messages, each with the memories a companion should recall for it. Most are about something
   * a memory bears on without naming it; those marked as a direct question ask for the memory itself.
   */
  messages: { text: string; relevant: string[]; ambiguous: string[]; kind?: 'direct question' }[];
  /** Messages that change something known, each with the memory it replaces. */
  updates: { text: string; replaces: string; ambiguous: string[] }[];
  /** Two statements that say the same thing, different things, or the opposite with "not". */
  statements: { a: string; b: string; kind: 'same' | 'different' | 'negation'; note?: string }[];
  /** The model is an English model. These show what happens outside English. */
  languages: {
    sets: { language: string; memories: string[]; messages: string[] }[];
    acrossLanguages: { memory: string; questions: { language: string; text: string }[] };
  };
}

export interface MessagePair extends Scored {
  message: string;
  memory: string;
  /** True when the message asks for the memory itself, as in "Where do I live?". */
  direct: boolean;
  /** Pairs nobody could label with confidence. They are measured and shown, and left out of every rule. */
  ambiguous: boolean;
}

export interface StatementPair {
  a: string;
  b: string;
  kind: Dataset['statements'][number]['kind'];
  note?: string;
  score: number;
}

export interface LanguageResult {
  language: string;
  /** Similarity of every message with every memory of the same language. None of them are related. */
  unrelated: number[];
  /** The same messages against the memories in English, which is how the app stores them. Also unrelated. */
  unrelatedToEnglish: number[];
  /** The question about the user's city in this language, against the memory in English. */
  acrossLanguages: number;
}

export interface Measured {
  /** Every message against every memory. */
  recall: MessagePair[];
  /** Every update against every memory; the positive is the memory it replaces. */
  related: MessagePair[];
  statements: StatementPair[];
  languages: LanguageResult[];
}

type Embed = (texts: string[]) => Promise<number[][]>;

async function against(
  embed: Embed,
  memories: Record<string, string>,
  messages: { text: string; positive: string[]; ambiguous: string[]; direct?: boolean }[],
): Promise<MessagePair[]> {
  const keys = Object.keys(memories);
  const memoryVectors = await embed(keys.map((key) => memories[key] as string));
  const messageVectors = await embed(messages.map((message) => message.text));
  return messages.flatMap((message, m) =>
    keys.map((key, k) => {
      const positive = message.positive.includes(key);
      return {
        message: message.text,
        memory: memories[key] as string,
        direct: message.direct === true,
        positive,
        ambiguous: !positive && message.ambiguous.includes(key),
        score: cosine(messageVectors[m] ?? [], memoryVectors[k] ?? []),
      };
    }),
  );
}

export async function measure(embed: Embed, data: Dataset): Promise<Measured> {
  const recall = await against(
    embed,
    data.memories,
    data.messages.map((message) => ({
      text: message.text,
      positive: message.relevant,
      ambiguous: message.ambiguous,
      direct: message.kind === 'direct question',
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

  const [englishMemory = []] = await embed([data.languages.acrossLanguages.memory]);
  const questions = await embed(data.languages.acrossLanguages.questions.map((question) => question.text));
  const languages: LanguageResult[] = [];
  const englishMemories = await embed(data.languages.sets[0]?.memories ?? []);
  for (const set of data.languages.sets) {
    const memoryVectors = await embed(set.memories);
    const messageVectors = await embed(set.messages);
    const question = data.languages.acrossLanguages.questions.findIndex((q) => q.language === set.language);
    languages.push({
      language: set.language,
      unrelated: messageVectors.flatMap((message) => memoryVectors.map((memory) => cosine(message, memory))),
      unrelatedToEnglish: messageVectors.flatMap((message) =>
        englishMemories.map((memory) => cosine(message, memory)),
      ),
      acrossLanguages: cosine(questions[question] ?? [], englishMemory),
    });
  }
  return { recall, related, statements, languages };
}

/** The pairs a rule is run on: everything that could be labelled with confidence. */
export function labelled(pairs: readonly MessagePair[]): MessagePair[] {
  return pairs.filter((pair) => !pair.ambiguous);
}

/**
 * The statement pairs the duplicate cut-off is chosen on: same meaning against different
 * meaning. Denials written with "not", "no" or "never" are left out, because the engine
 * recognises those words and keeps such a pair apart whatever it scores.
 */
export function duplicatePairs(statements: readonly StatementPair[]): Scored[] {
  return statements
    .filter((pair) => pair.kind === 'same' || pair.kind === 'different')
    .map((pair) => ({ score: pair.score, positive: pair.kind === 'same' }));
}
