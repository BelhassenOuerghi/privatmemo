import { Tokenizer } from '@huggingface/tokenizers';
import type { InferenceSession, Tensor } from 'onnxruntime-web';
import { SENTENCE_MODEL } from './model';
import { l2Normalize, meanPool, truncateIds } from './pooling';

export interface SentenceEncoder {
  /** One vector of length 1 per text, in the same order. */
  embed(texts: readonly string[]): Promise<number[][]>;
}

/** What the encoder needs from a tokenizer and a model, so its own logic can be tested without either. */
export interface EncoderParts {
  /** Token ids for one text, including the opening and closing tokens. */
  encode(text: string): number[];
  /** Runs the model on one sequence. Returns the hidden state of every token: shape [1, tokens, dim]. */
  run(ids: readonly number[]): Promise<{ data: ArrayLike<number>; dims: readonly number[] }>;
  dim: number;
  maxTokens: number;
}

export function createEncoder(parts: EncoderParts): SentenceEncoder {
  const encodeOne = async (text: string): Promise<number[]> => {
    const ids = truncateIds(parts.encode(text), parts.maxTokens);
    const { data, dims } = await parts.run(ids);
    if (dims.length !== 3 || dims[0] !== 1 || dims[1] !== ids.length || dims[2] !== parts.dim) {
      throw new Error(`Unexpected model output shape [${dims.join(', ')}] for ${ids.length} tokens`);
    }
    return l2Normalize(meanPool(data, ids.length, parts.dim));
  };

  // The runtime handles one sequence at a time, so calls wait for each other.
  let queue: Promise<unknown> = Promise.resolve();

  return {
    embed(texts) {
      const result = queue.then(async () => {
        const vectors: number[][] = [];
        // One text per run, never a padded batch. With this quantised model a padded run does not give
        // the same numbers as an unpadded one, so batching would make a text's vector depend on what it
        // was sent with, under the same embedder id.
        for (const text of texts) vectors.push(await encodeOne(text));
        return vectors;
      });
      queue = result.catch(() => undefined);
      return result;
    },
  };
}

/** The part of ONNX Runtime used here. It is passed in, so the same code runs in a browser worker and in Node. */
export interface OrtRuntime {
  InferenceSession: {
    create(model: Uint8Array, options?: InferenceSession.SessionOptions): Promise<InferenceSession>;
  };
  Tensor: new (type: 'int64', data: BigInt64Array, dims: readonly number[]) => Tensor;
}

export interface ModelFiles {
  model: Uint8Array;
  /** The parsed `tokenizer.json`. */
  tokenizer: object;
  /** The parsed `tokenizer_config.json`. */
  tokenizerConfig: object;
}

/** Builds the encoder from the model files: tokenizer, then an inference session on the WebAssembly backend. */
export async function loadSentenceEncoder(ort: OrtRuntime, files: ModelFiles): Promise<SentenceEncoder> {
  const tokenizer = new Tokenizer(files.tokenizer, files.tokenizerConfig);
  const session = await ort.InferenceSession.create(files.model, { executionProviders: ['wasm'] });
  const outputName = session.outputNames[0];
  if (!outputName) throw new Error('The model declares no output');

  return createEncoder({
    dim: SENTENCE_MODEL.dim,
    maxTokens: SENTENCE_MODEL.maxTokens,
    encode: (text) => tokenizer.encode(text).ids,
    async run(ids) {
      const shape = [1, ids.length];
      const result = await session.run({
        input_ids: new ort.Tensor(
          'int64',
          BigInt64Array.from(ids, (id) => BigInt(id)),
          shape,
        ),
        // No padding, so every position is a real token of the first (and only) segment.
        attention_mask: new ort.Tensor('int64', new BigInt64Array(ids.length).fill(1n), shape),
        token_type_ids: new ort.Tensor('int64', new BigInt64Array(ids.length), shape),
      });
      const hidden = result[outputName];
      if (!hidden) throw new Error(`The model returned no "${outputName}"`);
      return { data: hidden.data as Float32Array, dims: hidden.dims };
    },
  });
}
