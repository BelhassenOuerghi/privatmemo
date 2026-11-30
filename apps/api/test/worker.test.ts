import { type ChatEvent, decodeEvent } from '@privatmemo/core';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Env } from '../src/env';
import worker from '../src/index';
import { Quota } from '../src/quota';

const ORIGIN = 'https://privatmemo.example';

/** The parts of Durable Object storage that `Quota` uses, backed by a Map. */
function fakeStorage() {
  const map = new Map<string, unknown>();
  let alarm: number | null = null;
  return {
    map,
    alarmTime: () => alarm,
    async get(key: string) {
      return map.get(key);
    },
    async put(entries: Record<string, unknown>) {
      for (const [key, value] of Object.entries(entries)) map.set(key, value);
    },
    async getAlarm() {
      return alarm;
    },
    async setAlarm(time: number) {
      alarm = time;
    },
    async deleteAll() {
      map.clear();
      alarm = null;
    },
  };
}

function setup(vars: Partial<Env> = {}) {
  const storage = fakeStorage();
  const quota = new Quota({ storage } as never, {} as never);
  const assets = vi.fn(async () => new Response('<html>app</html>'));
  const days: string[] = [];
  const env = {
    ASSETS: { fetch: assets },
    QUOTA: {
      idFromName: (name: string) => {
        days.push(name);
        return name;
      },
      get: () => quota,
    },
    ...vars,
  } as unknown as Env;
  const call = (path: string, init: RequestInit & { ip?: string } = {}) => {
    const headers = new Headers(init.headers);
    if (init.ip) headers.set('cf-connecting-ip', init.ip);
    return worker.fetch(new Request(`${ORIGIN}${path}`, { ...init, headers }) as never, env);
  };
  const post = (path: string, body: unknown, extra: RequestInit & { ip?: string } = {}) =>
    call(path, { method: 'POST', body: JSON.stringify(body), ...extra });
  return { env, storage, quota, assets, days, call, post };
}

const GROQ = { GROQ_API_KEY: 'gk', GROQ_MODEL: 'groq-model' };
const CHAT = { messages: [{ role: 'user', content: 'Hello' }] };

function upstream(lines: string[]): Response {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const line of lines) controller.enqueue(encoder.encode(`data: ${line}\n\n`));
        controller.close();
      },
    }),
    { status: 200 },
  );
}

const delta = (text: string) => JSON.stringify({ choices: [{ delta: { content: text } }] });

async function events(response: Response): Promise<ChatEvent[]> {
  const text = await response.text();
  return text
    .split('\n\n')
    .filter((block) => block.startsWith('data: '))
    .map((block) => decodeEvent(block.slice(6)))
    .filter((event): event is ChatEvent => event !== null);
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('routing', () => {
  it('hands everything that is not under /api/ to the static assets', async () => {
    const { call, assets } = setup();
    const response = await call('/app/memory');
    expect(await response.text()).toBe('<html>app</html>');
    expect(assets).toHaveBeenCalledOnce();
  });

  it('answers 404 for unknown API paths and 405 for the wrong method', async () => {
    const { call } = setup();
    expect((await call('/api/nope')).status).toBe(404);
    const wrong = await call('/api/chat');
    expect(wrong.status).toBe(405);
    expect(wrong.headers.get('allow')).toBe('POST');
    expect((await call('/api/health', { method: 'POST' })).status).toBe(405);
  });

  it('refuses requests from another website before doing any work', async () => {
    const { post, storage } = setup(GROQ);
    const response = await post('/api/chat', CHAT, { headers: { origin: 'https://evil.example' } });
    expect(response.status).toBe(403);
    expect(storage.map.size).toBe(0);
  });

  it('turns an unexpected failure into a 500 without leaking details', async () => {
    const { env, call } = setup();
    (env as unknown as { QUOTA: { get: () => never } }).QUOTA.get = () => {
      throw new Error('storage exploded: secret-detail');
    };
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const response = await call('/api/health');
    expect(response.status).toBe(500);
    expect(await response.text()).not.toContain('secret-detail');
  });
});

describe('GET /api/health', () => {
  it('reports that no model is configured, and the full quota', async () => {
    const { call } = setup();
    const body = (await (await call('/api/health')).json()) as {
      modelAvailable: boolean;
      providers: { name: string; state: string }[];
      quota: { remaining: number; perVisitorPerDay: number };
    };
    expect(body.modelAvailable).toBe(false);
    expect(body.providers.map((p) => p.state)).toEqual(['off', 'off', 'off']);
    expect(body.quota).toMatchObject({ remaining: 60, perVisitorPerDay: 60 });
  });

  it('lists ready providers without exposing their keys', async () => {
    const { call } = setup(GROQ);
    const text = await (await call('/api/health')).text();
    expect(JSON.parse(text).modelAvailable).toBe(true);
    expect(text).toContain('groq-model');
    expect(text).not.toContain('gk');
  });

  it('reports Workers AI as configured when the Worker has its binding and a model id, without calling it', async () => {
    // The health endpoint says what is configured. It does not try the model, so `ready` is not a promise
    // that it answers: this binding would refuse every request.
    const run = vi.fn(async () => new Response(null, { status: 500 }));
    const ready = setup({ AI: { run }, WORKERS_AI_MODEL: '@cf/some/model' });
    const body = (await (await ready.call('/api/health')).json()) as {
      modelAvailable: boolean;
      providers: { name: string; state: string; model?: string }[];
    };
    expect(body.modelAvailable).toBe(true);
    expect(body.providers[1]).toEqual({
      name: 'workers-ai',
      label: 'Cloudflare Workers AI',
      state: 'ready',
      model: '@cf/some/model',
    });
    expect(run).not.toHaveBeenCalled();

    // With the model id left empty it is switched off, binding or not.
    const off = setup({ AI: { run }, WORKERS_AI_MODEL: '' });
    expect(
      ((await (await off.call('/api/health')).json()) as { modelAvailable: boolean }).modelAvailable,
    ).toBe(false);
    expect(await (await off.post('/api/chat', CHAT)).json()).toEqual({ error: 'no_model' });
    expect(run).not.toHaveBeenCalled();
  });

  it('does not consume quota', async () => {
    const { call, storage } = setup();
    await call('/api/health');
    await call('/api/health');
    expect(storage.map.has('total')).toBe(false);
    expect([...storage.map.keys()].some((key) => key.startsWith('v:'))).toBe(false);
  });
});

describe('POST /api/chat', () => {
  it('rejects a malformed body', async () => {
    const { post, call } = setup(GROQ);
    expect((await post('/api/chat', { messages: [] })).status).toBe(400);
    expect((await call('/api/chat', { method: 'POST', body: '{broken' })).status).toBe(400);
  });

  it('answers 503 no_model without consuming quota when no provider is configured', async () => {
    const { post, storage } = setup();
    const response = await post('/api/chat', CHAT);
    expect(response.status).toBe(503);
    expect(await response.json()).toEqual({ error: 'no_model' });
    expect(storage.map.size).toBe(0);
  });

  it('streams meta, deltas and done, and counts one request', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        upstream([
          delta('Hel'),
          delta('lo'),
          JSON.stringify({ choices: [], usage: { prompt_tokens: 7, completion_tokens: 2 } }),
          '[DONE]',
        ]),
      ),
    );
    const { post, storage } = setup(GROQ);
    const response = await post('/api/chat', CHAT, { ip: '203.0.113.7' });

    expect(response.status).toBe(200);
    expect(response.headers.get('content-type')).toContain('text/event-stream');
    expect(response.headers.get('cache-control')).toBe('no-store');
    expect(response.headers.get('x-quota-remaining')).toBe('59');
    expect(await events(response)).toEqual([
      { type: 'meta', provider: 'groq', providerLabel: 'Groq', model: 'groq-model' },
      { type: 'delta', text: 'Hel' },
      { type: 'delta', text: 'lo' },
      { type: 'done', usage: { promptTokens: 7, completionTokens: 2 } },
    ]);
    expect(storage.map.get('total')).toBe(1);
  });

  it('answers through the Workers AI binding, without a key and without a request of its own', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const named = (text: string) =>
      JSON.stringify({ model: '@cf/some/model-as-served', choices: [{ delta: { content: text } }] });
    const run = vi.fn(async () =>
      upstream([
        named('Hi'),
        JSON.stringify({ usage: { prompt_tokens: 5, completion_tokens: 1 } }),
        '[DONE]',
      ]),
    );
    const { post, storage } = setup({ AI: { run }, WORKERS_AI_MODEL: '@cf/some/model' });

    expect(await events(await post('/api/chat', CHAT))).toEqual([
      {
        type: 'meta',
        provider: 'workers-ai',
        providerLabel: 'Cloudflare Workers AI',
        model: '@cf/some/model-as-served',
      },
      { type: 'delta', text: 'Hi' },
      { type: 'done', usage: { promptTokens: 5, completionTokens: 1 } },
    ]);
    expect(run).toHaveBeenCalledOnce();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(storage.map.get('total')).toBe(1);
  });

  it('reports the model the provider says answered, which a router may have chosen itself', async () => {
    const routed = (text: string) =>
      JSON.stringify({
        model: 'meta-llama/llama-3.3-70b-instruct:free',
        choices: [{ delta: { content: text } }],
      });
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => upstream([routed('Hi'), '[DONE]'])),
    );
    const { post } = setup({ OPENROUTER_API_KEY: 'ok', OPENROUTER_MODEL: 'openrouter/free' });
    const [meta] = await events(await post('/api/chat', CHAT));
    expect(meta).toMatchObject({ provider: 'openrouter', model: 'meta-llama/llama-3.3-70b-instruct:free' });
  });

  it('reports the configured id when the provider only names the model after it has started writing', async () => {
    // The name is fixed when the first text arrives; a later one comes too late for the meta event.
    const late = JSON.stringify({ model: 'named/too-late', choices: [{ delta: { content: ' there' } }] });
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => upstream([delta('Hi'), late, '[DONE]'])),
    );
    const { post } = setup({ OPENROUTER_API_KEY: 'ok', OPENROUTER_MODEL: 'openrouter/free' });
    const [meta] = await events(await post('/api/chat', CHAT));
    expect(meta).toMatchObject({ provider: 'openrouter', model: 'openrouter/free' });
  });

  it('takes the name from a chunk that arrives before the first text', async () => {
    const roleOnly = JSON.stringify({ model: 'named/early', choices: [{ delta: { role: 'assistant' } }] });
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => upstream([roleOnly, delta('Hi'), '[DONE]'])),
    );
    const { post } = setup({ OPENROUTER_API_KEY: 'ok', OPENROUTER_MODEL: 'openrouter/free' });
    const [meta] = await events(await post('/api/chat', CHAT));
    expect(meta).toMatchObject({ model: 'named/early' });
  });

  it('keeps the configured model id when the provider names none, or names something that is not a model id', async () => {
    for (const named of [undefined, '', '<img src=x onerror=alert(1)>', 'x'.repeat(200)]) {
      vi.stubGlobal(
        'fetch',
        vi.fn(async () =>
          upstream([JSON.stringify({ model: named, choices: [{ delta: { content: 'Hi' } }] }), '[DONE]']),
        ),
      );
      const { post } = setup(GROQ);
      const [meta] = await events(await post('/api/chat', CHAT));
      expect(meta).toMatchObject({ provider: 'groq', model: 'groq-model' });
    }
  });

  it('sends an error event when the provider fails after it has started answering', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        upstream([delta('Half'), JSON.stringify({ error: { message: 'upstream overloaded' } })]),
      ),
    );
    const { post } = setup(GROQ);
    const received = await events(await post('/api/chat', CHAT));
    expect(received.map((event) => event.type)).toEqual(['meta', 'delta', 'error']);
    expect(JSON.stringify(received)).not.toContain('upstream overloaded');
  });

  it('answers 503 with which providers were tried, never their error text, and logs the failure', async () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('internal detail: key gk is over quota', { status: 429 })),
    );
    const { post, storage } = setup(GROQ);
    const response = await post('/api/chat', CHAT);
    const text = await response.text();
    expect(response.status).toBe(503);
    expect(JSON.parse(text)).toEqual({
      error: 'providers_unavailable',
      tried: [{ provider: 'groq', status: 429 }],
    });
    expect(text).not.toContain('internal detail');
    // Nothing was served, so nothing is counted.
    expect(storage.map.get('total')).toBe(0);
    const logged = warn.mock.calls.flat().join(' ');
    expect(logged).toContain('provider=groq status=429');
    expect(logged).not.toContain('internal detail');
  });

  it('refuses an oversized body with 413 before it reaches a model', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const { post } = setup(GROQ);
    const response = await post('/api/chat', { messages: [{ role: 'user', content: 'x'.repeat(70_000) }] });
    expect(response.status).toBe(413);
    expect(await response.json()).toEqual({ error: 'too_large' });
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('moves on to the next provider when the first answers 200 but writes nothing', async () => {
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(upstream([]))
        .mockResolvedValueOnce(upstream([delta('Hi'), '[DONE]'])),
    );
    const { post } = setup({ ...GROQ, OPENROUTER_API_KEY: 'ok', OPENROUTER_MODEL: 'openrouter/free' });
    const received = await events(await post('/api/chat', CHAT));
    expect(received[0]).toMatchObject({ type: 'meta', provider: 'openrouter' });
    expect(received.map((event) => event.type)).toEqual(['meta', 'delta', 'done']);
  });

  it('counts every address in one IPv6 /64 as the same visitor', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => upstream([delta('ok'), '[DONE]'])),
    );
    const { post } = setup({ ...GROQ, DAILY_LIMIT_PER_VISITOR: '1' });
    expect((await post('/api/chat', CHAT, { ip: '2001:db8:aaaa:bbbb::1' })).status).toBe(200);
    expect((await post('/api/chat', CHAT, { ip: '2001:db8:aaaa:bbbb::14' })).status).toBe(429);
    expect((await post('/api/chat', CHAT, { ip: '2001:db8:aaaa:cccc::1' })).status).toBe(200);
  });

  it('allows nothing when the total limit is set to zero', async () => {
    const { post } = setup({ ...GROQ, DAILY_LIMIT_TOTAL: '0' });
    const response = await post('/api/chat', CHAT);
    expect(response.status).toBe(429);
    expect(await response.json()).toMatchObject({ reason: 'total' });
  });

  it('refuses a visitor who has used their daily requests, and says when it resets', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => upstream([delta('ok'), '[DONE]'])),
    );
    const { post } = setup({ ...GROQ, DAILY_LIMIT_PER_VISITOR: '1' });
    expect((await post('/api/chat', CHAT, { ip: '203.0.113.7' })).status).toBe(200);

    const refused = await post('/api/chat', CHAT, { ip: '203.0.113.7' });
    expect(refused.status).toBe(429);
    const body = (await refused.json()) as { error: string; reason: string; resetsAt: string };
    expect(body).toMatchObject({ error: 'quota', reason: 'visitor' });
    expect(new Date(body.resetsAt).getTime()).toBeGreaterThan(Date.now());

    // Another visitor is not affected.
    expect((await post('/api/chat', CHAT, { ip: '203.0.113.8' })).status).toBe(200);
  });

  it('never stores the visitor address, only a hash of it', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => upstream([delta('ok'), '[DONE]'])),
    );
    const { post, storage, days } = setup(GROQ);
    await post('/api/chat', CHAT, { ip: '203.0.113.7' });
    const keys = [...storage.map.keys()];
    expect(keys.some((key) => key.includes('203.0.113.7'))).toBe(false);
    expect(keys.filter((key) => key.startsWith('v:'))).toHaveLength(1);
    expect(days[0]).toMatch(/^day:\d{4}-\d{2}-\d{2}$/);

    // The hash is salted with a random value kept inside the counter, so the same address
    // gives a different key in another counter and cannot be recomputed from outside.
    const other = setup(GROQ);
    await other.post('/api/chat', CHAT, { ip: '203.0.113.7' });
    const visitorKey = (map: Map<string, unknown>) => [...map.keys()].find((k) => k.startsWith('v:'));
    expect(visitorKey(other.storage.map)).not.toBe(visitorKey(storage.map));
    expect(String(storage.map.get('salt'))).toMatch(/^[0-9a-f]{32}$/);
  });
});

describe('POST /api/extract', () => {
  const completion = (content: string) =>
    new Response(JSON.stringify({ choices: [{ message: { content } }] }), { status: 200 });

  it('returns validated memories and keeps only references the model was shown', async () => {
    const fetchMock = vi.fn(async () =>
      completion(
        'Here you go: {"memories":[{"text":"Lives in Berlin","type":"fact","importance":0.7,"attribute":"location","replaces":"m1"},{"text":"x","type":"fact"}]}',
      ),
    );
    vi.stubGlobal('fetch', fetchMock);
    const { post } = setup(GROQ);
    const response = await post('/api/extract', {
      message: 'I moved to Berlin',
      known: [{ id: 'm1', text: 'Lives in Lisbon', type: 'fact', attribute: 'location' }],
    });
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({
      memories: [
        { text: 'Lives in Berlin', type: 'fact', importance: 0.7, attribute: 'location', replaces: 'm1' },
      ],
      provider: 'groq',
    });
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    const sent = JSON.parse(String(init.body)) as { stream: boolean; messages: { content: string }[] };
    expect(sent.stream).toBe(false);
    expect(sent.messages[0]?.content).toContain('[m1] Lives in Lisbon');
  });

  it('answers 400 for a bad body and 503 when no model can do it', async () => {
    const withModel = setup(GROQ);
    expect((await withModel.post('/api/extract', { message: '' })).status).toBe(400);

    const withoutModel = setup();
    expect(await (await withoutModel.post('/api/extract', { message: 'I moved to Berlin' })).json()).toEqual({
      error: 'no_model',
    });

    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('down', { status: 500 })),
    );
    expect((await withModel.post('/api/extract', { message: 'I moved to Berlin' })).status).toBe(503);
    // The failed extraction is not counted against the visitor.
    expect(withModel.storage.map.get('total')).toBe(0);
  });
});

describe('Quota', () => {
  it('counts per visitor and stops at the limit', async () => {
    const storage = fakeStorage();
    const quota = new Quota({ storage } as never, {} as never);
    expect(await quota.take('a', 2, 100)).toEqual({ allowed: true, remaining: 1 });
    expect(await quota.take('a', 2, 100)).toEqual({ allowed: true, remaining: 0 });
    expect(await quota.take('a', 2, 100)).toEqual({ allowed: false, remaining: 0, reason: 'visitor' });
    expect(await quota.take('b', 2, 100)).toEqual({ allowed: true, remaining: 1 });
    expect(storage.map.get('total')).toBe(3);
  });

  it('stops everyone at the global limit', async () => {
    const quota = new Quota({ storage: fakeStorage() } as never, {} as never);
    await quota.take('a', 10, 2);
    await quota.take('b', 10, 2);
    expect(await quota.take('c', 10, 2)).toEqual({ allowed: false, remaining: 0, reason: 'total' });
  });

  it('reports what is left without consuming it, and agrees with take', async () => {
    const quota = new Quota({ storage: fakeStorage() } as never, {} as never);
    expect(await quota.peek('a', 3, 100)).toEqual({ allowed: true, remaining: 3 });
    await quota.take('a', 3, 100);
    expect(await quota.peek('a', 3, 100)).toEqual({ allowed: true, remaining: 2 });
    await quota.take('a', 3, 100);
    await quota.take('a', 3, 100);
    expect(await quota.peek('a', 3, 100)).toEqual({ allowed: false, remaining: 0, reason: 'visitor' });
    // The global ceiling caps what a single visitor is told they have left.
    expect(await quota.peek('b', 3, 4)).toEqual({ allowed: true, remaining: 1 });
  });

  it('gives a request back when it could not be served', async () => {
    const storage = fakeStorage();
    const quota = new Quota({ storage } as never, {} as never);
    await quota.take('a', 2, 100);
    await quota.take('a', 2, 100);
    await quota.refund('a');
    expect(await quota.peek('a', 2, 100)).toEqual({ allowed: true, remaining: 1 });
    expect(storage.map.get('total')).toBe(1);
    // Refunding a visitor who has nothing counted changes nothing.
    await quota.refund('nobody');
    expect(storage.map.get('total')).toBe(1);
  });

  it('schedules its clean-up as soon as it stores anything, even if it is only asked what is left', async () => {
    const storage = fakeStorage();
    const quota = new Quota({ storage } as never, {} as never);
    // A health check creates the day's salt without counting a request.
    await quota.peek('a', 5, 100);
    expect(storage.map.size).toBe(1);
    expect(storage.alarmTime()).toBeGreaterThan(Date.now());
  });

  it('gives an object that has a salt but no clean-up scheduled one the next time it wakes up', async () => {
    // Storage as an earlier version could leave it: a salt, written by a health check, and no alarm.
    const storage = fakeStorage();
    storage.map.set('salt', 'a'.repeat(32));
    const quota = new Quota({ storage } as never, {} as never);
    await quota.peek('a', 5, 100);
    expect(storage.alarmTime()).toBeGreaterThan(Date.now());
  });

  it('tries again when scheduling the clean-up fails', async () => {
    const storage = fakeStorage();
    const setAlarm = storage.setAlarm;
    storage.setAlarm = async () => {
      throw new Error('storage unavailable');
    };
    const quota = new Quota({ storage } as never, {} as never);
    await expect(quota.peek('a', 5, 100)).rejects.toThrow('storage unavailable');
    expect(storage.alarmTime()).toBeNull();

    storage.setAlarm = setAlarm;
    await quota.peek('a', 5, 100);
    expect(storage.alarmTime()).toBeGreaterThan(Date.now());
  });

  it('schedules its own clean-up once, and the alarm deletes everything', async () => {
    const storage = fakeStorage();
    const quota = new Quota({ storage } as never, {} as never);
    await quota.take('a', 5, 100);
    const first = storage.alarmTime();
    expect(first).toBeGreaterThan(Date.now());
    await new Promise((resolve) => setTimeout(resolve, 3));
    await quota.take('a', 5, 100);
    await quota.peek('b', 5, 100);
    expect(storage.alarmTime()).toBe(first);

    await quota.alarm();
    expect(storage.map.size).toBe(0);
    expect(await quota.peek('a', 5, 100)).toEqual({ allowed: true, remaining: 5 });
  });
});
