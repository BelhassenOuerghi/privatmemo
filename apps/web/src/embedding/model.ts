import type { SimilarityCalibration } from '@privatmemo/core';
import manifest from '../../model.manifest.json';

/**
 * The sentence-embedding model the app runs on the user's device.
 *
 * all-MiniLM-L6-v2 (Apache-2.0) maps a sentence to 384 numbers so that sentences with a
 * similar meaning end up close together. This is the 8-bit quantised ONNX export: 22 MiB,
 * small enough to serve as one static file from the app's own origin. The exact files and
 * their checksums are pinned in `model.manifest.json`.
 */
export const SENTENCE_MODEL = {
  name: manifest.name,
  /**
   * Stored with every vector. It names the weights, the quantisation and the pooling, since changing
   * any of them changes the vectors. All vectors come from the WebAssembly runtime, one text per run.
   */
  embedderId: 'all-MiniLM-L6-v2-q8-mean',
  dim: 384,
  /**
   * The model's own limit: longer texts are cut to this many tokens. It was trained on sequences
   * of up to 128, so very long texts are outside what it has seen; memories and messages here are short.
   */
  maxTokens: 256,
  files: {
    model: 'onnx/model_quantized.onnx',
    tokenizer: 'tokenizer.json',
    tokenizerConfig: 'tokenizer_config.json',
  },
} as const;

export interface PinnedFile {
  path: string;
  bytes: number;
  sha256: string;
}

/** Size and SHA-256 of every model file, as pinned in the manifest. The browser checks them before using a file. */
export const PINNED_FILES: readonly PinnedFile[] = manifest.files;

/**
 * Cut-offs for this model. Each value is what the rule in `calibration/analysis.ts` picks on
 * the sentences in `calibration/pairs.json`; `calibration/REPORT.md` has the numbers, and a
 * test fails if these values and that rule ever disagree.
 *
 * They hold for English text only. The model is an English model: text in another language,
 * and above all in another script, turns into much the same vector whatever it says, so
 * unrelated memories would pass. The report measures this. Whatever uses this model has to
 * keep it to text it can read.
 *
 * `duplicate` is at the strictest value on purpose: the model scores "meeting on Monday" and
 * "meeting on Tuesday" at 0.94, so it is not trusted to say that two statements are the same.
 */
export const SENTENCE_CALIBRATION: SimilarityCalibration = {
  minRelevance: 0.3,
  duplicate: 0.99,
  related: 0.25,
};
