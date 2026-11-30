import { combineScore, cosine, DEFAULT_WEIGHTS, type Embedder, tokenize } from '@privatmemo/core';
import type { Conversation, Question, Turn } from './locomo';

/**
 * A retrieval method: for one question, every turn of its conversation, best first.
 * `prepare` sees the whole conversation once (to index or embed it).
 */
export interface Retriever {
  name: string;
  /** One sentence for the report. */
  description: string;
  prepare(conversation: Conversation): Promise<(question: Question) => Promise<string[]>>;
}

/** Turn ids ordered by score, highest first; ties keep the order of the conversation. */
function rank(turns: readonly Turn[], scores: readonly number[]): string[] {
  return turns
    .map((turn, index) => ({ id: turn.id, index, score: scores[index] ?? 0 }))
    .sort((a, b) => b.score - a.score || a.index - b.index)
    .map((item) => item.id);
}

/** No retrieval at all: the most recent turns, as a chat that only keeps a window of history sees them. */
export const recentWindow: Retriever = {
  name: 'Recent turns',
  description:
    'No retrieval: the last turns of the conversation, newest first. What a sliding window of history gives.',
  async prepare(conversation) {
    const newestFirst = [...conversation.turns].reverse().map((turn) => turn.id);
    return async () => newestFirst;
  },
};

export interface Bm25Options {
  k1?: number;
  b?: number;
}

/** Okapi BM25 scores of every document for a query. Exported for testing. */
export function bm25Scores(
  documents: readonly string[][],
  query: readonly string[],
  options: Bm25Options = {},
): number[] {
  const { k1 = 1.2, b = 0.75 } = options;
  const total = documents.length;
  const averageLength = documents.reduce((sum, document) => sum + document.length, 0) / Math.max(1, total);
  const documentFrequency = new Map<string, number>();
  for (const document of documents) {
    for (const term of new Set(document)) documentFrequency.set(term, (documentFrequency.get(term) ?? 0) + 1);
  }
  const terms = [...new Set(query)];
  return documents.map((document) => {
    const counts = new Map<string, number>();
    for (const term of document) counts.set(term, (counts.get(term) ?? 0) + 1);
    let score = 0;
    for (const term of terms) {
      const frequency = counts.get(term);
      if (!frequency) continue;
      const containing = documentFrequency.get(term) ?? 0;
      const idf = Math.log(1 + (total - containing + 0.5) / (containing + 0.5));
      const length = averageLength === 0 ? 0 : document.length / averageLength;
      score += (idf * frequency * (k1 + 1)) / (frequency + k1 * (1 - b + b * length));
    }
    return score;
  });
}

/** The standard lexical baseline, with the same tokenizer the app's own word matching uses. */
export const bm25: Retriever = {
  name: 'BM25',
  description: 'The standard word-matching baseline (Okapi BM25, k1 1.2, b 0.75), over single turns.',
  async prepare(conversation) {
    const documents = conversation.turns.map((turn) => tokenize(turn.text));
    return async (question) => rank(conversation.turns, bm25Scores(documents, tokenize(question.text)));
  },
};

/** Nearest turns by cosine similarity, with any embedder. */
export function dense(name: string, description: string, embedder: Pick<Embedder, 'embed'>): Retriever {
  return {
    name,
    description,
    async prepare(conversation) {
      const vectors = await embedder.embed(conversation.turns.map((turn) => turn.text));
      return async (question) => {
        const [query = []] = await embedder.embed([question.text]);
        return rank(
          conversation.turns,
          vectors.map((vector) => cosine(query, vector)),
        );
      };
    },
  };
}

/**
 * The app's own ranking formula applied to raw turns: relevance from the embedder, recency
 * as the engine computes it, and a constant importance, since raw turns have none. The
 * question is taken to be asked right after the last turn.
 */
export function engineScore(
  name: string,
  description: string,
  embedder: Pick<Embedder, 'embed'>,
  halfLifeDays = 30,
): Retriever {
  return {
    name,
    description,
    async prepare(conversation) {
      const vectors = await embedder.embed(conversation.turns.map((turn) => turn.text));
      const times = conversation.turns
        .map((turn) => turn.time)
        .filter((time): time is number => time !== null);
      const now = times.length > 0 ? Math.max(...times) : 0;
      const recencies = conversation.turns.map((turn) =>
        turn.time === null ? 0 : 0.5 ** ((now - turn.time) / 86_400_000 / halfLifeDays),
      );
      return async (question) => {
        const [query = []] = await embedder.embed([question.text]);
        return rank(
          conversation.turns,
          vectors.map((vector, index) =>
            combineScore(
              {
                relevance: Math.max(0, cosine(query, vector)),
                recency: recencies[index] ?? 0,
                importance: 0.5,
              },
              DEFAULT_WEIGHTS,
            ),
          ),
        );
      };
    },
  };
}

/** Reciprocal rank fusion: a turn's score is the sum of 1 / (k + its rank) over the rankings. */
export function fuse(rankings: readonly (readonly string[])[], k = 60): string[] {
  const scores = new Map<string, number>();
  for (const ranking of rankings) {
    for (const [position, id] of ranking.entries()) {
      scores.set(id, (scores.get(id) ?? 0) + 1 / (k + position + 1));
    }
  }
  const first = rankings[0] ?? [];
  const order = new Map(first.map((id, position) => [id, position]));
  return [...scores.keys()].sort(
    (a, b) => (scores.get(b) ?? 0) - (scores.get(a) ?? 0) || (order.get(a) ?? 0) - (order.get(b) ?? 0),
  );
}

/** Two methods combined by reciprocal rank fusion, the usual way to pair word matching with a model. */
export function hybrid(name: string, description: string, first: Retriever, second: Retriever): Retriever {
  return {
    name,
    description,
    async prepare(conversation) {
      const [a, b] = await Promise.all([first.prepare(conversation), second.prepare(conversation)]);
      return async (question) => fuse([await a(question), await b(question)]);
    },
  };
}

/**
 * A score put on a common footing: mean 0 and standard deviation 1 over the units of one
 * conversation, for one question. A score that is the same for every unit becomes 0.
 */
export function standardised(scores: readonly number[]): number[] {
  const count = Math.max(1, scores.length);
  const mean = scores.reduce((sum, value) => sum + value, 0) / count;
  const spread = Math.sqrt(scores.reduce((sum, value) => sum + (value - mean) ** 2, 0) / count) || 1;
  return scores.map((value) => (value - mean) / spread);
}

/**
 * BM25 and an embedder, combined by their scores and not by their ranks: each score is
 * standardised over the turns of the conversation and the two are added, with equal weights.
 * Nothing is fitted. The learned ranker in `research/` found this to do most of what it does.
 */
export function scoresAdded(name: string, description: string, embedder: Pick<Embedder, 'embed'>): Retriever {
  return {
    name,
    description,
    async prepare(conversation) {
      const documents = conversation.turns.map((turn) => tokenize(turn.text));
      const vectors = await embedder.embed(conversation.turns.map((turn) => turn.text));
      return async (question) => {
        const [query = []] = await embedder.embed([question.text]);
        const words = standardised(bm25Scores(documents, tokenize(question.text)));
        const meaning = standardised(vectors.map((vector) => cosine(query, vector)));
        return rank(
          conversation.turns,
          words.map((value, index) => value + (meaning[index] ?? 0)),
        );
      };
    },
  };
}
