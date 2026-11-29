/**
 * Runs the sentence model off the main thread, so encoding never blocks typing or scrolling.
 * This file is only glue: fetching and checking the files is in `fetchModel.ts`, the model
 * itself in `sentenceEncoder.ts`, and both are tested without a browser.
 */

// The WebAssembly runtime is built into the app's own assets, so it is served from this origin.
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import * as ort from 'onnxruntime-web/wasm';
import { fetchModelFiles } from './fetchModel';
import type { WorkerRequest, WorkerResponse } from './protocol';
import { loadSentenceEncoder, type SentenceEncoder } from './sentenceEncoder';

/** The two members of the worker's global scope used here, typed for this protocol. */
interface WorkerScope {
  onmessage: ((event: { data: WorkerRequest }) => void) | null;
  postMessage(message: WorkerResponse): void;
}
const scope = self as unknown as WorkerScope;

const reasonOf = (error: unknown) => (error instanceof Error ? error.message : 'unknown error');

let encoder: SentenceEncoder | null = null;

async function load(base: string): Promise<void> {
  // One thread: more would need cross-origin isolation headers, and sentences this short do not need it.
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = { wasm: wasmUrl };
  encoder = await loadSentenceEncoder(ort, await fetchModelFiles((url) => fetch(url), base));
  // Run once before reporting ready, so a runtime that loads but cannot compute is caught here.
  await encoder.embed(['ready']);
}

scope.onmessage = ({ data }) => {
  if (data.type === 'load') {
    load(data.base).then(
      () => scope.postMessage({ type: 'ready' }),
      (error) => scope.postMessage({ type: 'failed', reason: reasonOf(error) }),
    );
    return;
  }
  if (!encoder) {
    scope.postMessage({ type: 'error', id: data.id, reason: 'the model is not loaded' });
    return;
  }
  encoder.embed(data.texts).then(
    (vectors) => scope.postMessage({ type: 'vectors', id: data.id, vectors }),
    (error) => scope.postMessage({ type: 'error', id: data.id, reason: reasonOf(error) }),
  );
};
