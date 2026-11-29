import type { Embedder } from '@privatmemo/core';
import { SENTENCE_CALIBRATION, SENTENCE_MODEL } from './model';
import type { WorkerRequest, WorkerResponse } from './protocol';

/** The worker as this module sees it. A real `Worker` is wrapped into this in `main.tsx`; tests pass a fake. */
export interface EmbeddingPort {
  post(request: WorkerRequest): void;
  /** Registers the handlers. `onCrash` is for errors the worker did not report itself. */
  listen(onMessage: (response: WorkerResponse) => void, onCrash: (reason: string) => void): void;
  close(): void;
}

export interface WorkerEmbedderOptions {
  /** The URL of the folder that holds the model files. */
  base: string;
  /** How long the first download and start-up may take. Generous: it is about 36 MiB on a first visit. */
  loadTimeoutMs?: number;
  /** How long one request may take once the model is running. */
  embedTimeoutMs?: number;
}

interface Pending {
  count: number;
  resolve(vectors: number[][]): void;
  reject(error: Error): void;
  timer: ReturnType<typeof setTimeout>;
}

/**
 * Starts the sentence model in a worker. Resolves with an embedder once the model has been
 * downloaded, verified and run once; rejects if any of that fails or takes too long, in
 * which case the worker is shut down and the app keeps matching words.
 */
export function loadWorkerEmbedder(port: EmbeddingPort, options: WorkerEmbedderOptions): Promise<Embedder> {
  const { base, loadTimeoutMs = 180_000, embedTimeoutMs = 30_000 } = options;
  const pending = new Map<number, Pending>();
  let nextId = 0;
  let broken: Error | null = null;

  /** Stops everything: a worker that crashed or hung is not asked again. */
  const stop = (error: Error) => {
    if (broken) return;
    broken = error;
    for (const request of pending.values()) {
      clearTimeout(request.timer);
      request.reject(error);
    }
    pending.clear();
    port.close();
  };

  const embedder: Embedder = {
    id: SENTENCE_MODEL.embedderId,
    dim: SENTENCE_MODEL.dim,
    calibration: SENTENCE_CALIBRATION,
    storesVectors: true,
    embed(texts) {
      if (broken) return Promise.reject(broken);
      if (texts.length === 0) return Promise.resolve([]);
      return new Promise((resolve, reject) => {
        const id = nextId++;
        const timer = setTimeout(
          () => stop(new Error('the sentence model stopped answering')),
          embedTimeoutMs,
        );
        pending.set(id, { count: texts.length, resolve, reject, timer });
        port.post({ type: 'embed', id, texts });
      });
    },
  };

  return new Promise((resolve, reject) => {
    const loadTimer = setTimeout(() => {
      const error = new Error('the sentence model took too long to load');
      stop(error);
      reject(error);
    }, loadTimeoutMs);

    port.listen(
      (response) => {
        if (response.type === 'ready') {
          clearTimeout(loadTimer);
          resolve(embedder);
          return;
        }
        if (response.type === 'failed') {
          clearTimeout(loadTimer);
          const error = new Error(response.reason);
          stop(error);
          reject(error);
          return;
        }
        const request = pending.get(response.id);
        if (!request) return;
        pending.delete(response.id);
        clearTimeout(request.timer);
        if (response.type === 'error') {
          request.reject(new Error(response.reason));
          return;
        }
        const wellFormed =
          response.vectors.length === request.count &&
          response.vectors.every((vector) => vector.length === SENTENCE_MODEL.dim);
        if (wellFormed) request.resolve(response.vectors);
        else request.reject(new Error('the sentence model returned vectors of the wrong shape'));
      },
      (reason) => {
        clearTimeout(loadTimer);
        const error = new Error(reason);
        stop(error);
        reject(error);
      },
    );
    port.post({ type: 'load', base });
  });
}
