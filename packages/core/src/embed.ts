/**
 * An embedder turns text into a vector. The app prefers a neural sentence
 * embedder that runs in the browser; `HashingEmbedder` is the dependency-free
 * fallback that works instantly and offline.
 */
/**
 * Similarity cut-offs for one embedder. Cosine values from different embedders are not on
 * the same scale: 0.3 is a strong match for a sentence model and a weak one for word hashing.
 */
export interface SimilarityCalibration {
  /** A memory less similar to the message than this is not recalled. */
  minRelevance: number;
  /** Two statements at least this similar are treated as the same memory. */
  duplicate: number;
  /** A memory at least this similar to the message is offered to the extractor as something the message may replace. */
  related: number;
}

export interface Embedder {
  /** Stored with every vector so vectors from different embedders are never compared. */
  readonly id: string;
  readonly dim: number;
  readonly calibration: SimilarityCalibration;
  /**
   * Whether its vectors are kept with the memories. False for an embedder cheap enough to run
   * again every turn: its vectors are used for that turn and dropped, so a turn that falls back
   * to it never overwrites the stored vectors of a better embedder.
   */
  readonly storesVectors: boolean;
  embed(texts: string[]): Promise<number[][]>;
}

/** Hand-set values for the hashing embedder. They were chosen by reading examples, not fitted. */
export const HASHING_CALIBRATION: SimilarityCalibration = {
  minRelevance: 0.2,
  duplicate: 0.92,
  related: 0.2,
};

const STOPWORDS = new Set([
  'a',
  'an',
  'the',
  'and',
  'or',
  'but',
  'of',
  'to',
  'in',
  'on',
  'at',
  'for',
  'with',
  'by',
  'from',
  'is',
  'are',
  'was',
  'were',
  'be',
  'been',
  'am',
  'it',
  'its',
  'this',
  'that',
  'these',
  'those',
  'i',
  'me',
  'my',
  'you',
  'your',
  'we',
  'our',
  'they',
  'their',
  'them',
  'he',
  'she',
  'his',
  'her',
  'do',
  'does',
  'did',
  'have',
  'has',
  'had',
  'so',
  'as',
  'if',
  'then',
  'than',
  'too',
  'very',
  'can',
  'could',
  'will',
  'would',
  'should',
  'about',
  'again',
  'just',
  'yes',
]);

/** 32-bit FNV-1a. */
function fnv1a(text: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

/** Very light stemming so "interviews" and "interview" land in the same bucket. */
function stem(word: string): string {
  if (word.length > 5 && word.endsWith('ing')) return word.slice(0, -3);
  if (word.length > 4 && word.endsWith('ies')) return `${word.slice(0, -3)}y`;
  if (word.length > 4 && word.endsWith('ed')) return word.slice(0, -2);
  if (word.length > 3 && word.endsWith('s') && !word.endsWith('ss')) return word.slice(0, -1);
  return word;
}

export function tokenize(text: string): string[] {
  // "doesn't" becomes "does not", so the negation survives as its own token.
  const words =
    text
      .toLowerCase()
      .replace(/n't\b/g, ' not')
      .match(/[\p{L}\p{N}]+/gu) ?? [];
  return words.filter((word) => !STOPWORDS.has(word)).map(stem);
}

/**
 * Feature hashing over words and character trigrams. It captures word overlap
 * and spelling similarity, not meaning: "physician" and "doctor" stay far apart.
 * It exists so the app has working retrieval before (or without) the neural
 * model, and as the lexical baseline in the benchmark.
 */
export class HashingEmbedder implements Embedder {
  readonly id: string;
  readonly dim: number;
  readonly calibration = HASHING_CALIBRATION;
  /** Hashing a sentence takes microseconds, so there is nothing to gain from storing the result. */
  readonly storesVectors = false;

  constructor(dim = 384) {
    this.dim = dim;
    this.id = `hash-${dim}-v1`;
  }

  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((text) => this.embedOne(text));
  }

  embedOne(text: string): number[] {
    const vector = new Array<number>(this.dim).fill(0);

    const add = (feature: string, weight: number) => {
      const hash = fnv1a(feature);
      const index = hash % this.dim;
      // The sign comes from a high bit of a second hash. The lowest bit will not do: in FNV-1a it is tied to
      // the parity of the bucket index, so colliding features would always add up instead of cancelling.
      const sign = ((fnv1a(`#${feature}`) >>> 16) & 1) === 0 ? 1 : -1;
      vector[index] = (vector[index] ?? 0) + sign * weight;
    };

    for (const token of tokenize(text)) {
      add(`w:${token}`, 1);
      if (token.length >= 4) {
        const padded = `^${token}$`;
        for (let i = 0; i + 3 <= padded.length; i++) add(`c:${padded.slice(i, i + 3)}`, 0.3);
      }
    }

    let norm = 0;
    for (const value of vector) norm += value * value;
    if (norm === 0) return vector;
    const scale = 1 / Math.sqrt(norm);
    return vector.map((value) => value * scale);
  }
}
