import '@fontsource-variable/inter';
import '@fontsource-variable/space-grotesk';
import '@fontsource-variable/jetbrains-mono';
import './styles.css';
import { HashingEmbedder } from '@privatmemo/core';
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { createEmbedderSwitch } from './embedding/embedderSwitch';
import { SENTENCE_MODEL } from './embedding/model';
import type { WorkerResponse } from './embedding/protocol';
import { readableByModel } from './embedding/readable';
import { type EmbeddingPort, loadWorkerEmbedder } from './embedding/workerEmbedder';
import { browserActivity } from './lib/activity';
import { createApiClient } from './lib/api';
import { browserDeletions, browserPass, RESET_KEY } from './lib/pass';
import { AppProvider, type Services } from './state';
import { IdbStore } from './storage/idbStore';

/** Starts the sentence model in a worker and resolves once it is ready to use. */
function loadSentenceModel() {
  const worker = new Worker(new URL('./embedding/worker.ts', import.meta.url), { type: 'module' });
  const port: EmbeddingPort = {
    post: (request) => worker.postMessage(request),
    listen(onMessage, onCrash) {
      worker.onmessage = (event: MessageEvent<WorkerResponse>) => onMessage(event.data);
      worker.onerror = (event) => onCrash(event.message || 'the worker could not be started');
    },
    close: () => worker.terminate(),
  };
  return loadWorkerEmbedder(port, { base: new URL(`/models/${SENTENCE_MODEL.name}/`, location.origin).href });
}

/** Why the sentence model should not be loaded here, or null if it should. */
function whyNoModel(): 'unsupported' | 'data-saver' | null {
  if (typeof Worker === 'undefined' || typeof WebAssembly !== 'object') return 'unsupported';
  const connection = (navigator as Navigator & { connection?: { saveData?: boolean } }).connection;
  return connection?.saveData ? 'data-saver' : null;
}

const noModel = whyNoModel();
const services: Services = {
  store: new IdbStore(),
  api: createApiClient(undefined, {
    pass: browserPass(),
    deleting: browserDeletions(),
    resets: browserPass(RESET_KEY),
  }),
  activity: browserActivity(),
  embedders: createEmbedderSwitch(new HashingEmbedder(), noModel ? null : loadSentenceModel, {
    ...(noModel ? { unavailable: noModel } : {}),
    reads: readableByModel,
  }),
};

const container = document.getElementById('root');
if (!container) throw new Error('Missing #root element');

createRoot(container).render(
  <StrictMode>
    <AppProvider services={services}>
      <App />
    </AppProvider>
  </StrictMode>,
);
