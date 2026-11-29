import { describe, expect, it } from 'vitest';
import { l2Normalize, meanPool, truncateIds } from '../src/embedding/pooling';
import { createEncoder, type EncoderParts } from '../src/embedding/sentenceEncoder';

describe('truncateIds', () => {
  it('leaves a short sequence alone', () => {
    expect(truncateIds([101, 7, 102], 8)).toEqual([101, 7, 102]);
  });

  it('cuts a long sequence but keeps the closing token', () => {
    expect(truncateIds([101, 1, 2, 3, 4, 102], 4)).toEqual([101, 1, 2, 102]);
  });

  it('refuses a limit with no room for the two special tokens', () => {
    expect(() => truncateIds([101, 102], 1)).toThrow();
  });
});

describe('meanPool', () => {
  it('averages the token rows', () => {
    // Two tokens, three dimensions.
    expect(meanPool([1, 2, 3, 3, 4, 5], 2, 3)).toEqual([2, 3, 4]);
  });

  it('accepts a typed array, as the runtime returns', () => {
    expect(meanPool(new Float32Array([2, 4]), 2, 1)).toEqual([3]);
  });

  it('rejects data that does not match the stated shape', () => {
    expect(() => meanPool([1, 2, 3], 2, 2)).toThrow('Expected 2 x 2 values');
    expect(() => meanPool([], 0, 2)).toThrow();
  });
});

describe('l2Normalize', () => {
  it('scales to length 1 and keeps the direction', () => {
    expect(l2Normalize([3, 4])).toEqual([0.6, 0.8]);
  });

  it('returns a zero vector unchanged instead of dividing by zero', () => {
    expect(l2Normalize([0, 0])).toEqual([0, 0]);
  });
});

describe('createEncoder', () => {
  /** A stand-in model: two dimensions, every token's hidden state is [id, 1]. */
  const parts = (overrides: Partial<EncoderParts> = {}): EncoderParts & { runs: number[][] } => {
    const runs: number[][] = [];
    return {
      runs,
      dim: 2,
      maxTokens: 4,
      encode: (text) => [101, ...Array.from(text, (char) => char.charCodeAt(0)), 102],
      async run(ids) {
        runs.push([...ids]);
        return { data: ids.flatMap((id) => [id, 1]), dims: [1, ids.length, 2] };
      },
      ...overrides,
    };
  };

  it('returns one unit-length vector per text, in order', async () => {
    const vectors = await createEncoder(parts()).embed(['a', 'b']);
    expect(vectors).toHaveLength(2);
    for (const vector of vectors) expect(Math.hypot(...vector)).toBeCloseTo(1, 10);
    // 'a' is 97 and 'b' is 98, so the two means differ.
    expect(vectors[0]).not.toEqual(vectors[1]);
  });

  it('runs one text at a time, so a vector cannot depend on what it was sent with', async () => {
    const model = parts();
    const encoder = createEncoder(model);
    const [alone] = await encoder.embed(['a']);
    const [, together] = await encoder.embed(['zzz', 'a']);
    expect(together).toEqual(alone);
    expect(model.runs.every((ids) => ids.length <= model.maxTokens)).toBe(true);
  });

  it('cuts a text that is longer than the model allows', async () => {
    const model = parts();
    await createEncoder(model).embed(['abcdefgh']);
    expect(model.runs).toEqual([[101, 97, 98, 102]]);
  });

  it('rejects an output whose shape is not what the model promises', async () => {
    const wrong = parts({ run: async (ids) => ({ data: ids.map(() => 1), dims: [1, ids.length, 1] }) });
    await expect(createEncoder(wrong).embed(['a'])).rejects.toThrow('Unexpected model output shape');
  });

  it('keeps working after a failed call, and never overlaps two runs', async () => {
    let active = 0;
    let overlapped = false;
    let fail = true;
    const model = parts({
      async run(ids) {
        active += 1;
        if (active > 1) overlapped = true;
        await new Promise((resolve) => setTimeout(resolve, 2));
        active -= 1;
        if (fail) throw new Error('runtime stopped');
        return { data: ids.flatMap((id) => [id, 1]), dims: [1, ids.length, 2] };
      },
    });
    const encoder = createEncoder(model);
    const first = encoder.embed(['a']);
    fail = true;
    await expect(first).rejects.toThrow('runtime stopped');
    fail = false;
    const results = await Promise.all([encoder.embed(['a']), encoder.embed(['b']), encoder.embed(['c'])]);
    expect(results.map((vectors) => vectors.length)).toEqual([1, 1, 1]);
    expect(overlapped).toBe(false);
  });
});
