import type { SimilarityCalibration } from '@privatmemo/core';

/**
 * The sentence-embedding model the app runs on the user's device.
 *
 * all-MiniLM-L6-v2 (Apache-2.0) maps a sentence to 384 numbers so that sentences with a
 * similar meaning end up close together. This is the 8-bit quantised ONNX export: 22 MiB,
 * small enough to serve as one static file from the app's own origin. The exact files and
 * their checksums are pinned in `model.manifest.json`.
 */
export const SENTENCE_MODEL = {
  name: 'all-MiniLM-L6-v2',
  /** Stored with every vector. It names the weights, the quantisation and the pooling, since changing any of them changes the vectors. */
  embedderId: 'all-MiniLM-L6-v2-q8-mean',
  dim: 384,
  /** The sequence length the model was trained with. Longer texts are cut to it. */
  maxTokens: 256,
  files: {
    model: 'onnx/model_quantized.onnx',
    tokenizer: 'tokenizer.json',
    tokenizerConfig: 'tokenizer_config.json',
  },
} as const;

/**
 * Cut-offs for this model. Each value is what the rule in `calibration/analysis.ts` picks on
 * the sentences in `calibration/pairs.json`; `calibration/REPORT.md` has the numbers, and a
 * test fails if these values and that rule ever disagree.
 */
export const SENTENCE_CALIBRATION: SimilarityCalibration = {
  minRelevance: 0.3,
  duplicate: 0.89,
  related: 0.3,
};
