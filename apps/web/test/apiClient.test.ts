import { type ChatEvent, encodeEvent } from '@privatmemo/core';
import { describe, expect, it, vi } from 'vitest';
import { type ApiClientOptions, createApiClient } from '../src/lib/api';
import { memoryDeletions, memoryPass } from '../src/lib/pass';

const A_PASS = 'p'.repeat(43);

/** A client whose browser holds a pass, as every request below needs one. */
const withPass = (fetchImpl: Parameters<typeof createApiClient>[0], options: ApiClientOptions = {}) =>
  createApiClient(fetchImpl, { pass: memoryPass(A_PASS), ...options });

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
    const outcome = await withPass(fetchMock).chat(messages, (text) => partials.push(text));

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
    const outcome = await withPass(fetchMock).chat(messages);
    expect(outcome).toMatchObject({ kind: 'reply', text: 'Half an ans', truncated: true });
  });

  it('treats a stream with no text as no model', async () => {
    const outcome = await withPass(async () => eventStream([meta, { type: 'done' }])).chat(messages);
    expect(outcome).toEqual({ kind: 'unavailable', reason: 'no_model', posted: true });
  });

  it('reports the daily quota with its reset time', async () => {
    const response = new Response(JSON.stringify({ error: 'quota', resetsAt: '2026-11-30T00:00:00.000Z' }), {
      status: 429,
    });
    expect(await withPass(async () => response).chat(messages)).toEqual({
      kind: 'unavailable',
      reason: 'quota',
      posted: true,
      resetsAt: '2026-11-30T00:00:00.000Z',
    });
  });

  it('reports no model when the API has none, and offline when it cannot be reached', async () => {
    const noModel = new Response(JSON.stringify({ error: 'no_model' }), { status: 503 });
    expect(await withPass(async () => noModel).chat(messages)).toEqual({
      kind: 'unavailable',
      reason: 'no_model',
      posted: true,
    });
    const offline = async () => {
      throw new TypeError('Failed to fetch');
    };
    expect(await withPass(offline).chat(messages)).toEqual({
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
    const client = withPass(async () => stalled([meta, { type: 'delta', text: 'Half an ans' }]), {
      idleTimeoutMs: 30,
    });
    expect(await client.chat(messages)).toMatchObject({
      kind: 'reply',
      text: 'Half an ans',
      truncated: true,
    });
  });

  it('reports no model when nothing arrived at all', async () => {
    const client = withPass(async () => stalled([meta]), { idleTimeoutMs: 30 });
    expect(await client.chat(messages)).toEqual({ kind: 'unavailable', reason: 'no_model', posted: true });
  });

  it('passes an abort signal, so the browser can drop the connection', async () => {
    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => stalled([meta]));
    await withPass(fetchMock, { idleTimeoutMs: 30 }).chat(messages);
    const init = fetchMock.mock.calls[0]?.[1];
    expect(init?.signal?.aborted).toBe(true);
  });
});

describe('extract', () => {
  it('returns the candidates the API sends', async () => {
    const memories = [{ text: 'Lives in Berlin', type: 'fact', importance: 0.7 }];
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ memories }), { status: 200 }));
    const known = [{ id: 'm1', text: 'Lives in Lisbon', type: 'fact' as const }];
    expect(await withPass(fetchMock).extract('I moved to Berlin', known)).toEqual(memories);
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/extract');
    expect(JSON.parse(String(init.body))).toEqual({ message: 'I moved to Berlin', known });
  });

  it('returns null on any failure, so the caller falls back to the rules', async () => {
    expect(await withPass(async () => new Response('{}', { status: 503 })).extract('x', [])).toBeNull();
    expect(await withPass(async () => new Response('{"memories":"no"}')).extract('x', [])).toBeNull();
    expect(
      await withPass(async () => {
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
    expect(await withPass(async () => new Response(JSON.stringify(health))).health()).toEqual(health);
    expect(await withPass(async () => new Response('', { status: 500 })).health()).toBeNull();
    expect(
      await withPass(async () => {
        throw new Error('offline');
      }).health(),
    ).toBeNull();
  });
});

describe('a request that never answers', () => {
  const never = () => new Promise<Response>(() => {});

  it('gives up on a chat request the server does not start to answer, and says it was sent', async () => {
    let aborted = false;
    const client = withPass(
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
    const client = withPass(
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
    const client = withPass(async () => hanging, { extractTimeoutMs: 20 });
    expect(await client.extract('I live in Lisbon.', [])).toBeNull();
  });
});

describe('the access pass', () => {
  const ANSWERS = { email: 'ada@example.org', heardFrom: 'A talk', wantsToTest: 'Recall' };
  const OTHER_PASS = 'q'.repeat(43);
  const headerOf = (fetchMock: ReturnType<typeof vi.fn>, call = 0) =>
    new Headers((fetchMock.mock.calls[call]?.[1] as RequestInit | undefined)?.headers).get('authorization');

  it('sends nothing to a model without a pass: the reply is scripted, and extraction uses the rules', async () => {
    const fetchMock = vi.fn();
    const client = createApiClient(fetchMock, { pass: memoryPass() });
    expect(await client.chat(messages)).toEqual({ kind: 'unavailable', reason: 'no_pass', posted: false });
    expect(await client.extract('I live in Lisbon.', [])).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(client.hasPass()).toBe(false);
    // Without a place to keep a pass, it never has one.
    expect(await createApiClient(fetchMock).chat(messages)).toMatchObject({ reason: 'no_pass' });
  });

  it('carries the pass on every request to the server', async () => {
    const fetchMock = vi.fn(async (url: string) =>
      url.endsWith('/api/chat')
        ? eventStream([meta, { type: 'delta', text: 'Hi' }, { type: 'done' }])
        : new Response(JSON.stringify({ memories: [] })),
    );
    const client = withPass(fetchMock);
    await client.chat(messages);
    await client.extract('I live in Lisbon.', []);
    await client.health();
    expect([0, 1, 2].map((call) => headerOf(fetchMock, call))).toEqual(Array(3).fill(`Bearer ${A_PASS}`));
  });

  it('forgets a pass the server refuses, unless another tab has already put a new one in its place', async () => {
    const pass = memoryPass(A_PASS);
    const refused = async () => new Response('{"error":"pass"}', { status: 401 });
    expect(await createApiClient(refused, { pass }).chat(messages)).toEqual({
      kind: 'unavailable',
      reason: 'no_pass',
      posted: true,
    });
    expect(pass.get()).toBeNull();

    pass.set(A_PASS);
    expect(await createApiClient(refused, { pass }).extract('x', [])).toBeNull();
    expect(pass.get()).toBeNull();

    pass.set(A_PASS);
    const replaced = async () => {
      pass.set(OTHER_PASS);
      return new Response('{"error":"pass"}', { status: 401 });
    };
    await createApiClient(replaced, { pass }).chat(messages);
    expect(pass.get()).toBe(OTHER_PASS);
  });

  it("tells the pass's own daily limit from the network's", async () => {
    const limited = (reason: string) => async () =>
      new Response(JSON.stringify({ error: 'quota', reason, resetsAt: '2026-12-02T00:00:00.000Z' }), {
        status: 429,
      });
    expect(await withPass(limited('pass')).chat(messages)).toEqual({
      kind: 'unavailable',
      reason: 'pass_used',
      posted: true,
      resetsAt: '2026-12-02T00:00:00.000Z',
    });
    expect(await withPass(limited('visitor')).chat(messages)).toMatchObject({ reason: 'quota' });
  });

  it('forgets the pass when the server reports it unknown, and only then', async () => {
    const pass = memoryPass(A_PASS);
    const health = (valid: boolean) => async () =>
      new Response(JSON.stringify({ access: { messagesPerDay: 20, pass: { valid, remaining: 3 } } }));
    await createApiClient(health(true), { pass }).health();
    expect(pass.get()).toBe(A_PASS);
    await createApiClient(health(false), { pass }).health();
    expect(pass.get()).toBeNull();

    const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => new Response('{}'));
    await createApiClient(fetchMock, { pass }).health();
    // Without a pass, the status check carries none.
    const init = fetchMock.mock.calls[0]?.[1];
    expect(new Headers(init?.headers).has('authorization')).toBe(false);
  });

  it('keeps the pass the form returns', async () => {
    const pass = memoryPass();
    const fetchMock = vi.fn(
      async () => new Response(JSON.stringify({ pass: A_PASS, messagesPerDay: 20 }), { status: 201 }),
    );
    const client = createApiClient(fetchMock, { pass });
    const changes = vi.fn();
    client.onPassChange(changes);

    expect(await client.requestAccess(ANSWERS)).toEqual({ ok: true, messagesPerDay: 20 });
    expect(pass.get()).toBe(A_PASS);
    expect(client.hasPass()).toBe(true);
    expect(changes).toHaveBeenCalledOnce();
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/access');
    expect(init.method).toBe('POST');
    expect(JSON.parse(String(init.body))).toEqual(ANSWERS);
  });

  it('says why the form was not accepted, and keeps no pass', async () => {
    const answer =
      (status: number, body: unknown = {}) =>
      async () =>
        new Response(JSON.stringify(body), { status });
    const cases: [Parameters<typeof createApiClient>[0], string][] = [
      [answer(400), 'invalid'],
      [answer(413), 'invalid'],
      [answer(429), 'limit'],
      [answer(500), 'failed'],
      [answer(403), 'failed'],
      [answer(201, { pass: 'too-short' }), 'failed'],
      [
        async () => {
          throw new TypeError('network');
        },
        'offline',
      ],
    ];
    for (const [fetchImpl, reason] of cases) {
      const pass = memoryPass();
      expect(await createApiClient(fetchImpl, { pass }).requestAccess(ANSWERS)).toEqual({
        ok: false,
        reason,
      });
      expect(pass.get()).toBeNull();
    }
  });

  it('gives up on the form when the server does not answer in time', async () => {
    const hanging = (_url: string, init?: RequestInit) =>
      new Promise<Response>((_resolve, reject) =>
        init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))),
      );
    const client = createApiClient(hanging, { pass: memoryPass(), accessTimeoutMs: 20 });
    expect(await client.requestAccess(ANSWERS)).toEqual({ ok: false, reason: 'offline' });
  });

  it('stops using the pass at once when its answers are deleted, whatever the server says', async () => {
    const run = async (status: number | 'throws') => {
      const pass = memoryPass(A_PASS);
      const deleting = memoryDeletions();
      const fetchMock = vi.fn(async (_url: string, _init?: RequestInit) => {
        if (status === 'throws') throw new TypeError('network');
        return new Response(null, { status });
      });
      const result = await createApiClient(fetchMock, { pass, deleting }).deleteAccess();
      return { result, kept: pass.get(), toDelete: deleting.list(), init: fetchMock.mock.calls[0]?.[1] };
    };
    const deleted = await run(204);
    expect(deleted).toMatchObject({ result: 'deleted', kept: null, toDelete: [] });
    expect(deleted.init?.method).toBe('DELETE');
    expect(new Headers(deleted.init?.headers).get('authorization')).toBe(`Bearer ${A_PASS}`);
    expect(await run(404)).toMatchObject({ result: 'none', kept: null, toDelete: [] });
    expect(await run(401)).toMatchObject({ result: 'none', kept: null, toDelete: [] });
    // The server could not be asked: the pass is put aside for a later attempt, and not used again.
    expect(await run(500)).toMatchObject({ result: 'later', kept: null, toDelete: [A_PASS] });
    expect(await run('throws')).toMatchObject({ result: 'later', kept: null, toDelete: [A_PASS] });

    const fetchMock = vi.fn();
    expect(await createApiClient(fetchMock, { pass: memoryPass() }).deleteAccess()).toBe('none');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('treats something stored that is not a pass as no pass, and clears it on deletion', async () => {
    const pass = memoryPass('');
    const fetchMock = vi.fn();
    const client = createApiClient(fetchMock, { pass });
    expect(client.hasPass()).toBe(false);
    expect(await client.chat(messages)).toMatchObject({ reason: 'no_pass', posted: false });
    expect(await client.deleteAccess()).toBe('none');
    expect(pass.get()).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('puts the pass aside before it asks, so a page closed meanwhile still deletes it next time', async () => {
    const pass = memoryPass(A_PASS);
    const deleting = memoryDeletions();
    const seen: unknown[] = [];
    const client = createApiClient(
      async () => {
        seen.push(pass.get(), deleting.list());
        return new Promise<Response>(() => {});
      },
      { pass, deleting },
    );
    void client.deleteAccess();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(seen).toEqual([null, [A_PASS]]);
    expect(client.hasPass()).toBe(false);
  });

  it('tries the deletions it could not make again, and keeps only those that still fail', async () => {
    const OTHER = 'r'.repeat(43);
    const deleting = memoryDeletions([A_PASS, OTHER, 'not-a-pass']);
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) =>
      new Headers(init?.headers).get('authorization') === `Bearer ${A_PASS}`
        ? new Response(null, { status: 204 })
        : new Response(null, { status: 503 }),
    );
    const client = createApiClient(fetchMock, { pass: memoryPass(), deleting });
    await client.finishDeletions();
    // Something that is not a pass is dropped without being sent.
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(deleting.list()).toEqual([OTHER]);
  });

  it('deletes, instead of using, a pass whose form was overtaken by a deletion or an erase', async () => {
    const pass = memoryPass();
    const deleting = memoryDeletions();
    const resets = memoryPass();
    let answer: (response: Response) => void = () => {};
    const calls: string[] = [];
    const client = createApiClient(
      (url, init) => {
        calls.push(`${init?.method ?? 'GET'} ${url}`);
        if (init?.method === 'POST')
          return new Promise<Response>((resolve) => {
            answer = resolve;
          });
        return Promise.resolve(new Response(null, { status: 204 }));
      },
      { pass, deleting, resets },
    );
    const sending = client.requestAccess(ANSWERS);
    // Erased while the form is on its way, before this browser held any pass.
    expect(await client.deleteAccess()).toBe('none');
    answer(new Response(JSON.stringify({ pass: A_PASS, messagesPerDay: 20 }), { status: 201 }));
    expect(await sending).toEqual({ ok: false, reason: 'failed' });
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(pass.get()).toBeNull();
    expect(calls).toEqual(['POST /api/access', 'DELETE /api/access']);
    expect(deleting.list()).toEqual([]);
  });

  it('keeps the pass another tab got while the form was on its way, and deletes the second one', async () => {
    const pass = memoryPass();
    const deleting = memoryDeletions();
    const deleted: string[] = [];
    const client = createApiClient(
      async (_url, init) => {
        if (init?.method === 'DELETE') {
          deleted.push(new Headers(init.headers).get('authorization') ?? '');
          return new Response(null, { status: 204 });
        }
        pass.set(OTHER_PASS);
        return new Response(JSON.stringify({ pass: A_PASS, messagesPerDay: 20 }), { status: 201 });
      },
      { pass, deleting },
    );
    expect(await client.requestAccess(ANSWERS)).toEqual({ ok: true, messagesPerDay: 20 });
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(pass.get()).toBe(OTHER_PASS);
    expect(deleted).toEqual([`Bearer ${A_PASS}`]);
  });

  it('gives up on a status check that does not answer in time', async () => {
    const hanging = (_url: string, init?: RequestInit) =>
      new Promise<Response>((_resolve, reject) =>
        init?.signal?.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError'))),
      );
    expect(await createApiClient(hanging, { accessTimeoutMs: 20 }).health()).toBeNull();
  });

  it('keeps a pass another tab put in place while the status check was on its way', async () => {
    const pass = memoryPass(A_PASS);
    const client = createApiClient(
      async () => {
        pass.set(OTHER_PASS);
        return new Response(
          JSON.stringify({ access: { messagesPerDay: 20, pass: { valid: false, remaining: 0 } } }),
        );
      },
      { pass },
    );
    await client.health();
    expect(pass.get()).toBe(OTHER_PASS);
  });
});
