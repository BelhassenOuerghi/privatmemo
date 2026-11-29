/**
 * The arithmetic between the model's output and a sentence vector. Kept apart from the
 * runtime so it can be tested with plain numbers.
 */

/** Keeps a sequence within the model's limit: the first tokens, then the closing token it ended with. */
export function truncateIds(ids: readonly number[], maxTokens: number): number[] {
  if (maxTokens < 2) throw new Error('maxTokens must leave room for the opening and closing tokens');
  if (ids.length <= maxTokens) return [...ids];
  return [...ids.slice(0, maxTokens - 1), ids[ids.length - 1] as number];
}

/**
 * The mean of the token vectors. `hidden` holds `tokens` rows of `dim` values.
 * Sequences are run one at a time without padding, so every row is a real token
 * and no attention mask is needed.
 */
export function meanPool(hidden: ArrayLike<number>, tokens: number, dim: number): number[] {
  if (tokens < 1 || dim < 1 || hidden.length !== tokens * dim) {
    throw new Error(`Expected ${tokens} x ${dim} values, received ${hidden.length}`);
  }
  const sum = new Array<number>(dim).fill(0);
  for (let token = 0; token < tokens; token++) {
    const row = token * dim;
    for (let d = 0; d < dim; d++) sum[d] = (sum[d] as number) + (hidden[row + d] as number);
  }
  return sum.map((value) => value / tokens);
}

/** Scales a vector to length 1, so a dot product between two of them is their cosine similarity. */
export function l2Normalize(vector: readonly number[]): number[] {
  let squares = 0;
  for (const value of vector) squares += value * value;
  const norm = Math.sqrt(squares);
  return norm === 0 ? [...vector] : vector.map((value) => value / norm);
}
