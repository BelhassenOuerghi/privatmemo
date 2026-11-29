import { access, readFile } from 'node:fs/promises';
import * as ort from 'onnxruntime-web/wasm';
import { SENTENCE_MODEL } from '../src/embedding/model';
import { loadSentenceEncoder, type SentenceEncoder } from '../src/embedding/sentenceEncoder';
import type { Dataset } from './measure';

/** Where `pnpm fetch-model` puts the files, and where the app serves them from. */
const directory = new URL(`../public/models/${SENTENCE_MODEL.name}/`, import.meta.url);

export async function modelIsPresent(): Promise<boolean> {
  try {
    await Promise.all(Object.values(SENTENCE_MODEL.files).map((file) => access(new URL(file, directory))));
    return true;
  } catch {
    return false;
  }
}

/**
 * The same encoder the browser runs, on the same files and the same WebAssembly runtime,
 * so what is measured here is what the app does.
 */
export async function loadLocalEncoder(): Promise<SentenceEncoder> {
  if (!(await modelIsPresent())) {
    throw new Error('The embedding model is not downloaded. Run `pnpm fetch-model` first.');
  }
  ort.env.wasm.numThreads = 1;
  const json = async (file: string) => JSON.parse(await readFile(new URL(file, directory), 'utf8')) as object;
  return loadSentenceEncoder(ort, {
    model: new Uint8Array(await readFile(new URL(SENTENCE_MODEL.files.model, directory))),
    tokenizer: await json(SENTENCE_MODEL.files.tokenizer),
    tokenizerConfig: await json(SENTENCE_MODEL.files.tokenizerConfig),
  });
}

export async function loadDataset(): Promise<Dataset> {
  return JSON.parse(await readFile(new URL('./pairs.json', import.meta.url), 'utf8')) as Dataset;
}
