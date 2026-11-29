import { type ChatEvent, encodeEvent } from '@privatmemo/core';
import { describe, expect, it, vi } from 'vitest';
import { createApiClient } from '../src/lib/api';

function eventStream(events: ChatEvent[], status = 200): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const event of events) controller.enqueue(encoder.encode(encodeEvent(event)));
      controller.close();
    },
  });
  return new Response(body, { status });
}

const messages = [{ role: 'user' as const, content: 'Hi' }];
const meta: ChatEvent = { type: 'meta', provider: 'groq', providerLabel: 'Groq', model: 'some-model' };

describe('chat', () => {
  it('streams the reply and reports the provider and usage', async () => {
    const fetchMock = vi.fn(async () =>
      eventStream([
        meta,
        { type: 'delta', text: 'Hel' },
        { type: 'delta', text: 'lo' },
        { type: 'done', usage: { promptTokens: 9, completionTokens: 2 } },
      ]),
    );
    const partials: string[] = [];
    const outcome = await createApiClient(fetchMock).chat(messages, (text) => partials.push(text));

    expect(outcome).toEqual({
      kind: 'reply',
      text: 'Hello',
      provider: 'groq',
      providerLabel: 'Groq',
      model: 'some-model',
      usage: { promptTokens: 9, completionTokens: 2 },
      truncated: false,
    });
    expect(partials).toEqual(['Hel', 'Hello']);

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/chat');
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body))).toEqual({ messages });
  });

  it('keeps a partial reply and marks it truncated when the model stops early', async () => {
    const fetchMock = async () =>
      eventStream([meta, { type: 'delta', text: 'Half an ans' }, { type: 'error', message: 'stopped' }]);
    const outcome = await createApiClient(fetchMock).chat(messages);
    expect(outcome).toMatchObject({ kind: 'reply', text: 'Half an ans', truncated: true });
  });

  it('treats a stream with no text as no model', async () => {
    const outcome = await createApiClient(async () => eventStream([meta, { type: 'done' }])).chat(messages);
    expect(outcome).toEqual({ kind: 'unavailable', reason: 'no_model', posted: true });
  });

  it('reports the daily quota with its reset time', async () => {
    const response = new Response(JSON.stringify({ error: 'quota', resetsAt: '2026-11-30T00:00:00.000Z' }), {
      status: 429,
    });
    expect(await createApiClient(async () => response).chat(messages)).toEqual({
      kind: 'unavailable',
      reason: 'quota',
      posted: true,
      resetsAt: '2026-11-30T00:00:00.000Z',
    });
  });

  it('reports no model when the API has none, and offline when it cannot be reached', async () => {
    const noModel = new Response(JSON.stringify({ error: 'no_model' }), { status: 503 });
    expect(await createApiClient(async () => noModel).chat(messages)).toEqual({
      kind: 'unavailable',
      reason: 'no_model',
      posted: true,
    });
    const offline = async () => {
      throw new TypeError('Failed to fetch');
    };
    expect(await createApiClient(offline).chat(messages)).toEqual({
      kind: 'unavailable',
      reason: 'offline',
      posted: false,
    });
  });
});

describe('a stream that goes quiet', () => {
  /** Sends the given events and then never sends anything else and never closes. */
  function stalled(events: ChatEvent[]): Response {
    const encoder = new TextEncoder();
    return new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          for (const event of events) controller.enqueue(encoder.encode(encodeEvent(event)));
        },
      }),
      { status: 200 },
    );
  }

  it('returns what arrived, marked as cut off, instead of waiting forever', async () => {
    const client = createApiClient(async () => stalled([meta, { type: 'delta', text: 'Half an ans' }]), {
      idleTimeoutMs: 30,
    });
    expect(await client.chat(messages)).toMatchObject({
      kind: 'reply',
      text: 'Half an ans',
      truncated: true,
    });
  });

  it('reports no model when nothing arrived at all', async () => {
    const client = createApiClient(async () => stalled([meta]), { idleTimeoutMs: 30 });
    expect(await client.chat(messages)).toEqual({ kind: 'unavailable', reason: 'no_model', posted: true });
  });

  it('passes an abort signal, so the browser can drop the connection', async () => {
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => stalled([meta]));
    await createApiClient(fetchMock, { idleTimeoutMs: 30 }).chat(messages);
    const init = fetchMock.mock.calls[0]?.[1];
    expect(init?.signal?.aborted).toBe(true);
  });
});

describe('extract', () => {
  it('returns the candidates the API sends', async () => {
    const memories = [{ text: 'Lives in Berlin', type: 'fact', importance: 0.7 }];
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ memories }), { status: 200 }));
    const known = [{ id: 'm1', text: 'Lives in Lisbon', type: 'fact' as const }];
    expect(await createApiClient(fetchMock).extract('I moved to Berlin', known)).toEqual(memories);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/extract');
    expect(JSON.parse(String(init.body))).toEqual({ message: 'I moved to Berlin', known });
  });

  it('returns null on any failure, so the caller falls back to the rules', async () => {
    expect(
      await createApiClient(async () => new Response('{}', { status: 503 })).extract('x', []),
    ).toBeNull();
    expect(await createApiClient(async () => new Response('{"memories":"no"}')).extract('x', [])).toBeNull();
    expect(
      await createApiClient(async () => {
        throw new Error('offline');
      }).extract('x', []),
    ).toBeNull();
  });
});

describe('health', () => {
  it('returns the status, or null when the API cannot be reached', async () => {
    const health = {
      modelAvailable: false,
      providers: [],
      quota: { perVisitorPerDay: 60, totalPerDay: 3000, remaining: 60, resetsAt: 'x' },
    };
    expect(await createApiClient(async () => new Response(JSON.stringify(health))).health()).toEqual(health);
    expect(await createApiClient(async () => new Response('', { status: 500 })).health()).toBeNull();
    expect(
      await createApiClient(async () => {
        throw new Error('offline');
      }).health(),
    ).toBeNull();
  });
});

describe('a request that never answers', () => {
  const never = () => new Promise<Response>(() => {});

  it('gives up on a chat request the server does not start to answer, and says it was sent', async () => {
    let aborted = false;
    const client = createApiClient(
      (_url, init) => {
        init?.signal?.addEventListener('abort', () => {
          aborted = true;
        });
        return never();
      },
      { connectTimeoutMs: 20 },
    );
    expect(await client.chat(messages)).toEqual({ kind: 'unavailable', reason: 'offline', posted: true });
    expect(aborted).toBe(true);
  });

  it('gives up on an extraction request, so extraction falls back to the rules', async () => {
    let aborted = false;
    const client = createApiClient(
      (_url, init) => {
        init?.signal?.addEventListener('abort', () => {
          aborted = true;
        });
        return never();
      },
      { extractTimeoutMs: 20 },
    );
    expect(await client.extract('I live in Lisbon.', [])).toBeNull();
    expect(aborted).toBe(true);
  });

  it('also gives up when the answer starts but its body never arrives', async () => {
    const hanging = new Response(new ReadableStream({ start() {} }), { status: 200 });
    const client = createApiClient(async () => hanging, { extractTimeoutMs: 20 });
    expect(await client.extract('I live in Lisbon.', [])).toBeNull();
  });
});
