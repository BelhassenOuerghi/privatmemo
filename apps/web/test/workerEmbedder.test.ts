import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchVerified } from '../src/embedding/fetchModel';
import { SENTENCE_CALIBRATION, SENTENCE_MODEL } from '../src/embedding/model';
import type { WorkerRequest, WorkerResponse } from '../src/embedding/protocol';
import { type EmbeddingPort, loadWorkerEmbedder } from '../src/embedding/workerEmbedder';

const vector = (value: number) => new Array<number>(SENTENCE_MODEL.dim).fill(value);

/** A worker the test plays by hand. */
function fakePort() {
  const posted: WorkerRequest[] = [];
  let onMessage: (response: WorkerResponse) => void = () => {};
  let onCrash: (reason: string) => void = () => {};
  let closed = false;
  const port: EmbeddingPort = {
    post: (request) => posted.push(request),
    listen(message, crash) {
      onMessage = message;
      onCrash = crash;
    },
    close() {
      closed = true;
    },
  };
  return {
    port,
    posted,
    say: (response: WorkerResponse) => onMessage(response),
    crash: (reason: string) => onCrash(reason),
    closed: () => closed,
  };
}

const BASE = 'https://app.example/models/all-MiniLM-L6-v2/';

async function ready() {
  const worker = fakePort();
  const loading = loadWorkerEmbedder(worker.port, { base: BASE, embedTimeoutMs: 20 });
  worker.say({ type: 'ready' });
  return { worker, embedder: await loading };
}

afterEach(() => vi.useRealTimers());

describe('loadWorkerEmbedder', () => {
  it('asks the worker to load the model from the given folder, and resolves when it is ready', async () => {
    const { worker, embedder } = await ready();
    expect(worker.posted).toEqual([{ type: 'load', base: BASE }]);
    expect(embedder).toMatchObject({
      id: SENTENCE_MODEL.embedderId,
      dim: 384,
      calibration: SENTENCE_CALIBRATION,
      storesVectors: true,
    });
  });

  it('rejects and shuts the worker down when the model cannot be started', async () => {
    const worker = fakePort();
    const loading = loadWorkerEmbedder(worker.port, { base: BASE });
    worker.say({ type: 'failed', reason: 'onnx/model_quantized.onnx: the checksum does not match' });
    await expect(loading).rejects.toThrow('the checksum does not match');
    expect(worker.closed()).toBe(true);
  });

  it('rejects when the worker crashes while loading', async () => {
    const worker = fakePort();
    const loading = loadWorkerEmbedder(worker.port, { base: BASE });
    worker.crash('the worker could not be started');
    await expect(loading).rejects.toThrow('could not be started');
    expect(worker.closed()).toBe(true);
  });

  it('gives up when loading takes too long', async () => {
    vi.useFakeTimers();
    const worker = fakePort();
    const loading = loadWorkerEmbedder(worker.port, { base: BASE, loadTimeoutMs: 1000 });
    const outcome = expect(loading).rejects.toThrow('took too long to load');
    await vi.advanceTimersByTimeAsync(1001);
    await outcome;
    expect(worker.closed()).toBe(true);
  });
});

describe('the embedder that talks to the worker', () => {
  it('sends texts and returns the vectors, matching answers to requests by id', async () => {
    const { worker, embedder } = await ready();
    const first = embedder.embed(['a']);
    const second = embedder.embed(['b', 'c']);
    type EmbedRequest = Extract<WorkerRequest, { type: 'embed' }>;
    const [, one, two] = worker.posted as [WorkerRequest, EmbedRequest, EmbedRequest];
    expect(one).toEqual({ type: 'embed', id: one.id, texts: ['a'] });
    expect(two.texts).toEqual(['b', 'c']);

    // Answered out of order.
    worker.say({ type: 'vectors', id: two.id, vectors: [vector(2), vector(3)] });
    worker.say({ type: 'vectors', id: one.id, vectors: [vector(1)] });
    expect((await first)[0]?.[0]).toBe(1);
    expect((await second).map((v) => v[0])).toEqual([2, 3]);
  });

  it('answers an empty request without asking the worker', async () => {
    const { worker, embedder } = await ready();
    expect(await embedder.embed([])).toEqual([]);
    expect(worker.posted).toHaveLength(1);
  });

  it('rejects one request when the worker reports an error for it, and keeps working', async () => {
    const { worker, embedder } = await ready();
    const failing = embedder.embed(['a']);
    worker.say({ type: 'error', id: 0, reason: 'Unexpected model output shape' });
    await expect(failing).rejects.toThrow('Unexpected model output shape');

    const next = embedder.embed(['b']);
    worker.say({ type: 'vectors', id: 1, vectors: [vector(1)] });
    expect(await next).toHaveLength(1);
    expect(worker.closed()).toBe(false);
  });

  it('rejects vectors that are not what was asked for', async () => {
    const { worker, embedder } = await ready();
    const tooFew = embedder.embed(['a', 'b']);
    worker.say({ type: 'vectors', id: 0, vectors: [vector(1)] });
    await expect(tooFew).rejects.toThrow('wrong shape');

    const tooShort = embedder.embed(['a']);
    worker.say({ type: 'vectors', id: 1, vectors: [[1, 2, 3]] });
    await expect(tooShort).rejects.toThrow('wrong shape');
  });

  it('shuts a worker down that stops answering, and fails later requests at once', async () => {
    const { worker, embedder } = await ready();
    await expect(embedder.embed(['a'])).rejects.toThrow('stopped answering');
    expect(worker.closed()).toBe(true);
    const postedBefore = worker.posted.length;
    await expect(embedder.embed(['b'])).rejects.toThrow('stopped answering');
    expect(worker.posted).toHaveLength(postedBefore);
  });

  it('fails every waiting request when the worker crashes', async () => {
    const { worker, embedder } = await ready();
    const waiting = [embedder.embed(['a']), embedder.embed(['b'])];
    worker.crash('out of memory');
    for (const request of waiting) await expect(request).rejects.toThrow('out of memory');
    expect(worker.closed()).toBe(true);
  });

  it('ignores an answer to a request it no longer knows', async () => {
    const { worker, embedder } = await ready();
    worker.say({ type: 'vectors', id: 99, vectors: [vector(1)] });
    const request = embedder.embed(['a']);
    worker.say({ type: 'vectors', id: 0, vectors: [vector(1)] });
    expect(await request).toHaveLength(1);
  });
});

describe('fetchVerified', () => {
  const bytes = new TextEncoder().encode('model bytes');
  // SHA-256 of "model bytes".
  const file = {
    path: 'onnx/model.onnx',
    bytes: bytes.length,
    sha256: '',
  };
  const serve =
    (body: BodyInit, status = 200) =>
    async (_url: string) =>
      new Response(body, { status });

  it('returns the bytes when size and checksum match, and asks for the file under the base', async () => {
    const digest = await crypto.subtle.digest('SHA-256', bytes);
    file.sha256 = Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
    let asked = '';
    const result = await fetchVerified(
      async (url) => {
        asked = url;
        return new Response(bytes);
      },
      'https://app.example/models/m/',
      file,
    );
    expect(asked).toBe('https://app.example/models/m/onnx/model.onnx');
    expect(Array.from(result)).toEqual(Array.from(bytes));
  });

  it('refuses a file the server does not have', async () => {
    await expect(fetchVerified(serve('nope', 404), '/models/m/', file)).rejects.toThrow('answered 404');
  });

  it("refuses the app's own page, which a single-page app serves with status 200 for a missing file", async () => {
    await expect(
      fetchVerified(serve('<!doctype html><html><body>app</body></html>'), '/models/m/', file),
    ).rejects.toThrow(/expected \d+ bytes, received \d+/);
  });

  it('refuses a file of the right size with different content', async () => {
    await expect(fetchVerified(serve('MODEL BYTES'), '/models/m/', file)).rejects.toThrow(
      'checksum does not match',
    );
  });
});
