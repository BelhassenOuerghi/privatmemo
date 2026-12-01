import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  accessRequestSchema,
  accessStore,
  newPass,
  passFrom,
  passHash,
  RETENTION_DAYS,
  retentionCutoff,
} from '../src/access';
import worker from '../src/index';
import workerConfig from '../wrangler.jsonc?raw';
import { CHAT, delta, events, GROQ, setup, upstream } from './harness';
import { fakeD1 } from './stubs/d1';

const ANSWERS = { email: 'ada@example.org', heardFrom: 'A post on LinkedIn', wantsToTest: 'Memory recall' };
const DAY = '2026-12-01';
const NEXT_DAY = '2026-12-02';

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const bearer = (pass: string) => ({ authorization: `Bearer ${pass}` });

/** A provider that answers every request with one short reply. */
function answering() {
  const fetchMock = vi.fn(async () => upstream([delta('Hi'), '[DONE]']));
  vi.stubGlobal('fetch', fetchMock);
  return fetchMock;
}

/** A provider that answers an extraction request (not streamed) with no memories. */
const extracted = () =>
  new Response(JSON.stringify({ choices: [{ message: { content: '{"memories":[]}' } }] }), { status: 200 });

describe('the access form schema', () => {
  it('trims the answers and lowercases the address', () => {
    expect(
      accessRequestSchema.parse({
        email: '  Ada@Example.ORG ',
        heardFrom: ' a talk ',
        wantsToTest: ' recall ',
      }),
    ).toEqual({ email: 'ada@example.org', heardFrom: 'a talk', wantsToTest: 'recall' });
  });

  it('refuses what does not look like an address, and answers that are empty or too long', () => {
    for (const email of ['', 'ada', 'ada@', '@example.org', 'ada@example', 'a da@example.org', 'ada@.org'])
      expect(accessRequestSchema.safeParse({ ...ANSWERS, email }).success, email).toBe(false);
    expect(accessRequestSchema.safeParse({ ...ANSWERS, email: `${'a'.repeat(250)}@x.io` }).success).toBe(
      false,
    );
    expect(accessRequestSchema.safeParse({ ...ANSWERS, heardFrom: '  x ' }).success).toBe(false);
    expect(accessRequestSchema.safeParse({ ...ANSWERS, wantsToTest: 'x'.repeat(201) }).success).toBe(false);
    expect(accessRequestSchema.safeParse({ ...ANSWERS, wantsToTest: 'x'.repeat(200) }).success).toBe(true);
    expect(accessRequestSchema.safeParse({ email: ANSWERS.email }).success).toBe(false);
  });
});

describe('what the answers may contain', () => {
  it('refuses control characters and the marks that reorder text, in every field', () => {
    const bad = [
      'Linked\u001b[2Jin',
      'bell\u0007',
      'two\nlines',
      'tab\there',
      'evil\u202Etxt',
      'iso\u2066late',
      'nul\u0000',
    ];
    for (const text of bad) {
      expect(
        accessRequestSchema.safeParse({ ...ANSWERS, heardFrom: text }).success,
        JSON.stringify(text),
      ).toBe(false);
      expect(
        accessRequestSchema.safeParse({ ...ANSWERS, wantsToTest: text }).success,
        JSON.stringify(text),
      ).toBe(false);
    }
    expect(accessRequestSchema.safeParse({ ...ANSWERS, email: 'a\u001b]8;;x\u0007@b.co' }).success).toBe(
      false,
    );
    expect(accessRequestSchema.safeParse({ ...ANSWERS, email: 'ad\u202Ea@example.org' }).success).toBe(false);
  });

  it('keeps other languages and symbols, in one normal form', () => {
    const parsed = accessRequestSchema.parse({
      email: 'ada@example.org',
      heardFrom: 'Un collègue — via Slack 👋',
      wantsToTest: 'e\u0301 composed',
    });
    expect(parsed.heardFrom).toBe('Un collègue — via Slack 👋');
    expect(parsed.wantsToTest).toBe('\u00e9 composed');
  });
});

describe('passes', () => {
  it('are 43 URL-safe characters, and never the same twice', () => {
    const passes = new Set(Array.from({ length: 200 }, newPass));
    expect(passes.size).toBe(200);
    for (const pass of passes) expect(pass).toMatch(/^[A-Za-z0-9_-]{43}$/);
  });

  it('are stored as a SHA-256 hash', async () => {
    expect(await passHash('abc')).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
  });

  it('are read from a bearer header, and anything else in that header is malformed', () => {
    const pass = newPass();
    const request = (authorization?: string) =>
      new Request('https://x.example', authorization === undefined ? {} : { headers: { authorization } });
    expect(passFrom(request())).toBe('none');
    expect(passFrom(request(`Bearer ${pass}`))).toBe(pass);
    // The scheme is case-insensitive, and more than one space may follow it.
    expect(passFrom(request(`bearer ${pass}`))).toBe(pass);
    expect(passFrom(request(`BEARER  ${pass}`))).toBe(pass);
    for (const header of [
      '',
      'Bearer',
      `Basic ${pass}`,
      `Bearer ${pass}x`,
      `Bearer ${pass.slice(1)}`,
      'Bearer a.b',
    ])
      expect(passFrom(request(header)), header).toBe('malformed');
  });

  it('expire twelve months after the form', () => {
    expect(RETENTION_DAYS).toBe(365);
    expect(retentionCutoff(new Date('2026-12-01T10:00:00Z'))).toBe('2025-12-01T10:00:00.000Z');
  });
});

describe('the access table', () => {
  async function stored(perDay = 3) {
    const { db, sqlite } = fakeD1();
    const store = accessStore(db);
    await store.add('h1', ANSWERS, new Date(`${DAY}T09:00:00Z`));
    return { store, sqlite, perDay };
  }

  it('keeps the answers next to the hash, and nothing else about the visitor', async () => {
    const { sqlite } = await stored();
    expect(sqlite.prepare('SELECT * FROM access').all()).toEqual([
      {
        pass_hash: 'h1',
        email: ANSWERS.email,
        heard_from: ANSWERS.heardFrom,
        wants_to_test: ANSWERS.wantsToTest,
        created_at: `${DAY}T09:00:00.000Z`,
        day: DAY,
        replies: 0,
        extractions: 0,
      },
    ]);
  });

  it('counts replies down to the daily limit, then refuses them', async () => {
    const { store, perDay } = await stored();
    expect(await store.remaining('h1', DAY, perDay)).toBe(3);
    expect(await store.takeReply('h1', DAY, perDay)).toEqual({ ok: true, remaining: 2 });
    expect(await store.takeReply('h1', DAY, perDay)).toEqual({ ok: true, remaining: 1 });
    expect(await store.takeReply('h1', DAY, perDay)).toEqual({ ok: true, remaining: 0 });
    expect(await store.takeReply('h1', DAY, perDay)).toEqual({ ok: false, reason: 'used' });
    expect(await store.remaining('h1', DAY, perDay)).toBe(0);
  });

  it('starts every UTC day from zero, extractions included', async () => {
    const { store, sqlite, perDay } = await stored();
    for (let i = 0; i < 3; i++) await store.takeReply('h1', DAY, perDay);
    expect(await store.takeExtraction('h1', DAY)).toBe('ok');
    expect(await store.remaining('h1', NEXT_DAY, perDay)).toBe(3);
    expect(await store.takeReply('h1', NEXT_DAY, perDay)).toEqual({ ok: true, remaining: 2 });
    expect(sqlite.prepare('SELECT day, replies, extractions FROM access').get()).toEqual({
      day: NEXT_DAY,
      replies: 1,
      extractions: 0,
    });
  });

  it("refuses a request still dated yesterday once the row has moved on, and keeps today's count", async () => {
    const { store, sqlite, perDay } = await stored();
    await store.takeReply('h1', NEXT_DAY, perDay);
    // A request that worked out its day just before midnight arrives after one from the new day.
    expect(await store.takeReply('h1', DAY, perDay)).toEqual({ ok: false, reason: 'used' });
    expect(sqlite.prepare('SELECT day, replies FROM access').get()).toEqual({ day: NEXT_DAY, replies: 1 });
  });

  it('allows nothing when the limit is zero, on a new day too', async () => {
    const { store } = await stored();
    expect(await store.takeReply('h1', DAY, 0)).toEqual({ ok: false, reason: 'used' });
    expect(await store.takeReply('h1', NEXT_DAY, 0)).toEqual({ ok: false, reason: 'used' });
  });

  it('tells an unknown pass from one that is used up', async () => {
    const { store, perDay } = await stored();
    expect(await store.takeReply('nope', DAY, perDay)).toEqual({ ok: false, reason: 'unknown' });
    expect(await store.takeExtraction('nope', DAY)).toBe('unknown');
    expect(await store.remaining('nope', DAY, perDay)).toBeNull();
  });

  it('gives a refunded reply back, never below zero, and takes its extraction with it', async () => {
    const { store, sqlite, perDay } = await stored();
    await store.takeReply('h1', DAY, perDay);
    await store.takeReply('h1', DAY, perDay);
    await store.takeExtraction('h1', DAY);
    await store.takeExtraction('h1', DAY);
    await store.refundReply('h1', DAY);
    expect(sqlite.prepare('SELECT replies, extractions FROM access').get()).toEqual({
      replies: 1,
      extractions: 1,
    });
    await store.refundReply('h1', DAY);
    await store.refundReply('h1', DAY);
    expect(sqlite.prepare('SELECT replies, extractions FROM access').get()).toEqual({
      replies: 0,
      extractions: 0,
    });
    // A refund for another day changes nothing: the counts it would correct were already dropped.
    await store.takeReply('h1', DAY, perDay);
    await store.refundReply('h1', NEXT_DAY);
    expect(await store.remaining('h1', DAY, perDay)).toBe(2);
  });

  it('allows one extraction per reply served the same day', async () => {
    const { store, perDay } = await stored();
    expect(await store.takeExtraction('h1', DAY)).toBe('none');
    await store.takeReply('h1', DAY, perDay);
    expect(await store.takeExtraction('h1', DAY)).toBe('ok');
    expect(await store.takeExtraction('h1', DAY)).toBe('none');
    await store.refundExtraction('h1', DAY);
    expect(await store.takeExtraction('h1', DAY)).toBe('ok');
    // The reply was served yesterday: today there is nothing to extract for.
    expect(await store.takeExtraction('h1', NEXT_DAY)).toBe('none');
  });

  it('deletes one pass on request, and every pass older than the cut-off', async () => {
    const { db, sqlite } = fakeD1();
    const store = accessStore(db);
    await store.add('old', ANSWERS, new Date('2025-11-30T23:59:59Z'));
    await store.add('edge', ANSWERS, new Date('2025-12-01T10:00:00Z'));
    await store.add('new', ANSWERS, new Date(`${DAY}T09:00:00Z`));

    expect(await store.removeOlderThan(retentionCutoff(new Date('2026-12-01T10:00:00Z')))).toBe(1);
    expect(await store.remove('new')).toBe(true);
    expect(await store.remove('new')).toBe(false);
    expect(sqlite.prepare('SELECT pass_hash FROM access').all()).toEqual([{ pass_hash: 'edge' }]);
  });
});

describe('POST /api/access', () => {
  it('stores the answers under the hash of a new pass, and hands the pass out once', async () => {
    const { post, sqlite } = setup();
    const response = await post('/api/access', { ...ANSWERS, email: 'Ada@Example.org' });
    expect(response.status).toBe(201);
    expect(response.headers.get('cache-control')).toBe('no-store');
    const body = (await response.json()) as { pass: string; messagesPerDay: number };
    expect(body.messagesPerDay).toBe(20);
    expect(body.pass).toMatch(/^[A-Za-z0-9_-]{43}$/);

    const rows = sqlite.prepare('SELECT * FROM access').all() as Record<string, unknown>[];
    expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({ pass_hash: await passHash(body.pass), email: 'ada@example.org' });
    expect(JSON.stringify(rows)).not.toContain(body.pass);
  });

  it('refuses a malformed form without storing or counting it', async () => {
    const { post, call, sqlite, storage } = setup();
    expect((await post('/api/access', { ...ANSWERS, email: 'nope' })).status).toBe(400);
    expect((await call('/api/access', { method: 'POST', body: '{' })).status).toBe(400);
    expect((await post('/api/access', { ...ANSWERS, heardFrom: 'x'.repeat(5_000) })).status).toBe(413);
    expect(sqlite.prepare('SELECT COUNT(*) AS n FROM access').get()).toEqual({ n: 0 });
    expect(storage.map.size).toBe(0);
  });

  it('takes five forms per network a day, and a fixed number from everyone together', async () => {
    const { post, storage, call } = setup();
    for (let i = 0; i < 5; i++)
      expect((await post('/api/access', ANSWERS, { ip: '203.0.113.7' })).status).toBe(201);
    const sixth = await post('/api/access', ANSWERS, { ip: '203.0.113.7' });
    expect(sixth.status).toBe(429);
    expect(await sixth.json()).toMatchObject({ error: 'quota', reason: 'visitor' });
    expect((await post('/api/access', ANSWERS, { ip: '198.51.100.1' })).status).toBe(201);

    // Forms have counters of their own: the requests a network may make to a model are untouched.
    const health = (await (await call('/api/health', { ip: '203.0.113.7' })).json()) as {
      quota: { remaining: number };
    };
    expect(health.quota.remaining).toBe(60);

    storage.map.set('forms', 500);
    const full = await post('/api/access', ANSWERS, { ip: '192.0.2.9' });
    expect(full.status).toBe(429);
    expect(await full.json()).toMatchObject({ reason: 'total' });
  });

  it('takes the number of forms a network may send from the configuration', async () => {
    const { post } = setup({ DAILY_FORMS_PER_NETWORK: '1' });
    expect((await post('/api/access', ANSWERS)).status).toBe(201);
    expect((await post('/api/access', ANSWERS)).status).toBe(429);
  });

  it('answers 405 to other methods, naming the two it takes', async () => {
    const response = await setup().call('/api/access');
    expect(response.status).toBe(405);
    expect(response.headers.get('allow')).toBe('POST, DELETE');
  });

  it('refuses a form sent from another website', async () => {
    const { post, sqlite } = setup();
    expect((await post('/api/access', ANSWERS, { headers: { origin: 'https://evil.example' } })).status).toBe(
      403,
    );
    expect(sqlite.prepare('SELECT COUNT(*) AS n FROM access').get()).toEqual({ n: 0 });
  });
});

describe('DELETE /api/access', () => {
  it('deletes the answers of the pass it is given, and the pass stops working', async () => {
    answering();
    const { post, call, sqlite } = setup(GROQ);
    const { pass } = (await (await post('/api/access', ANSWERS)).json()) as { pass: string };
    await post('/api/access', { ...ANSWERS, email: 'someone@else.org' });

    const removed = await call('/api/access', { method: 'DELETE', headers: bearer(pass) });
    expect(removed.status).toBe(204);
    expect(await removed.text()).toBe('');
    expect(sqlite.prepare('SELECT email FROM access').all()).toEqual([{ email: 'someone@else.org' }]);

    expect((await call('/api/access', { method: 'DELETE', headers: bearer(pass) })).status).toBe(404);
    expect((await post('/api/chat', CHAT, { headers: bearer(pass) })).status).toBe(401);
  });

  it('refuses a request without a pass, or with something that is not one', async () => {
    const { call } = setup();
    expect((await call('/api/access', { method: 'DELETE' })).status).toBe(401);
    const malformed = await call('/api/access', { method: 'DELETE', headers: { authorization: 'Bearer x' } });
    expect(malformed.status).toBe(401);
    expect(malformed.headers.get('www-authenticate')).toBe('Bearer error="invalid_token"');
  });
});

describe('model requests with a pass', () => {
  async function withPass(vars = {}) {
    const harness = setup({ ...GROQ, ...vars });
    const { pass } = (await (await harness.post('/api/access', ANSWERS)).json()) as { pass: string };
    const health = async () =>
      (
        (await (await harness.call('/api/health', { headers: bearer(pass) })).json()) as {
          access: { messagesPerDay: number; pass?: { valid: boolean; remaining: number } };
        }
      ).access;
    return { ...harness, pass, health };
  }

  it('counts each reply against the pass and reports what is left', async () => {
    answering();
    const { post, pass, health } = await withPass();
    expect(await health()).toEqual({ messagesPerDay: 20, pass: { valid: true, remaining: 20 } });
    const response = await post('/api/chat', CHAT, { headers: bearer(pass) });
    expect(response.status).toBe(200);
    expect(response.headers.get('x-pass-remaining')).toBe('19');
    await response.text();
    expect(await health()).toEqual({ messagesPerDay: 20, pass: { valid: true, remaining: 19 } });
  });

  it('refuses a reply once the day is used, without calling a provider', async () => {
    const fetchMock = answering();
    const { post, pass, health } = await withPass({ DAILY_MESSAGES_PER_PASS: '2' });
    for (let i = 0; i < 2; i++) await (await post('/api/chat', CHAT, { headers: bearer(pass) })).text();
    expect(fetchMock).toHaveBeenCalledTimes(2);

    const refused = await post('/api/chat', CHAT, { headers: bearer(pass) });
    expect(refused.status).toBe(429);
    expect(await refused.json()).toMatchObject({ error: 'quota', reason: 'pass' });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(await health()).toEqual({ messagesPerDay: 2, pass: { valid: true, remaining: 0 } });
  });

  it('refuses an unknown or malformed pass with 401, before any counting', async () => {
    const fetchMock = answering();
    const { post, storage } = setup(GROQ);
    for (const headers of [bearer(newPass()), { authorization: 'Bearer not-a-pass' }]) {
      const response = await post('/api/chat', CHAT, { headers });
      expect(response.status).toBe(401);
      expect(await response.json()).toEqual({ error: 'pass' });
      expect((await post('/api/extract', { message: 'I live in Berlin' }, { headers })).status).toBe(401);
    }
    expect(fetchMock).not.toHaveBeenCalled();
    expect(storage.map.has('total')).toBe(false);
  });

  it('refuses a request to a model that carries no pass, before any counting', async () => {
    const fetchMock = answering();
    const { post, storage } = setup(GROQ);
    for (const path of ['/api/chat', '/api/extract']) {
      const response = await post(path, path === '/api/chat' ? CHAT : { message: 'I live in Berlin' }, {
        pass: false,
      });
      expect(response.status).toBe(401);
      expect(response.headers.get('www-authenticate')).toBe('Bearer');
    }
    expect(fetchMock).not.toHaveBeenCalled();
    expect(storage.map.has('total')).toBe(false);
  });

  it('gives the reply back when the network limit refuses it, or when no provider answers', async () => {
    const limited = await withPass({ DAILY_LIMIT_PER_VISITOR: '0' });
    expect((await limited.post('/api/chat', CHAT, { headers: bearer(limited.pass) })).status).toBe(429);
    expect((await limited.health()).pass).toEqual({ valid: true, remaining: 20 });

    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('down', { status: 500 })),
    );
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    const failing = await withPass();
    expect((await failing.post('/api/chat', CHAT, { headers: bearer(failing.pass) })).status).toBe(503);
    expect((await failing.health()).pass).toEqual({ valid: true, remaining: 20 });
  });

  it('serves one extraction per reply, and refuses extractions on their own', async () => {
    const fetchMock = vi.fn(async (_url: unknown, init?: RequestInit) =>
      JSON.parse(String(init?.body)).stream ? upstream([delta('Hi'), '[DONE]']) : extracted(),
    );
    vi.stubGlobal('fetch', fetchMock);
    const { post, pass } = await withPass();
    const extract = () => post('/api/extract', { message: 'I live in Berlin' }, { headers: bearer(pass) });

    // Not a used-up day, so not 429: there is no reply waiting for its extraction.
    const alone = await extract();
    expect(alone.status).toBe(409);
    expect(await alone.json()).toEqual({ error: 'no_reply' });
    expect(fetchMock).not.toHaveBeenCalled();

    await (await post('/api/chat', CHAT, { headers: bearer(pass) })).text();
    expect((await extract()).status).toBe(200);
    expect((await extract()).status).toBe(409);
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it('gives an extraction back when the network limit refuses it', async () => {
    answering();
    const { post, pass, sqlite } = await withPass({ DAILY_LIMIT_PER_VISITOR: '1' });
    await (await post('/api/chat', CHAT, { headers: bearer(pass) })).text();
    const refused = await post('/api/extract', { message: 'I live in Berlin' }, { headers: bearer(pass) });
    expect(refused.status).toBe(429);
    expect(await refused.json()).toMatchObject({ reason: 'visitor' });
    expect(sqlite.prepare('SELECT replies, extractions FROM access').get()).toEqual({
      replies: 1,
      extractions: 0,
    });
  });

  it('gives an extraction back when no provider answers it', async () => {
    let up = true;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => (up ? upstream([delta('Hi'), '[DONE]']) : new Response('down', { status: 500 }))),
    );
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    const { post, pass } = await withPass();
    await (await post('/api/chat', CHAT, { headers: bearer(pass) })).text();
    up = false;
    const extract = () => post('/api/extract', { message: 'I live in Berlin' }, { headers: bearer(pass) });
    expect((await extract()).status).toBe(503);
    // Still allowed: the failed attempt was given back.
    expect((await extract()).status).toBe(503);
    up = true;
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => extracted()),
    );
    expect((await extract()).status).toBe(200);
  });

  it('reports an unknown pass as not valid, and says nothing of a pass when none is sent', async () => {
    const { call } = setup();
    const unknown = (await (await call('/api/health', { headers: bearer(newPass()) })).json()) as {
      access: unknown;
    };
    expect(unknown.access).toEqual({ messagesPerDay: 20, pass: { valid: false, remaining: 0 } });
    const none = (await (await call('/api/health')).json()) as { access: unknown };
    expect(none.access).toEqual({ messagesPerDay: 20 });
  });

  it('streams the same events as without a pass', async () => {
    answering();
    const { post, pass } = await withPass();
    expect(await events(await post('/api/chat', CHAT, { headers: bearer(pass) }))).toEqual([
      { type: 'meta', provider: 'groq', providerLabel: 'Groq', model: 'groq-model' },
      { type: 'delta', text: 'Hi' },
      { type: 'done' },
    ]);
  });
});

describe('when the request counter fails after the pass was charged', () => {
  async function failing(method: 'take' | 'refund') {
    const harness = setup(GROQ);
    const { pass } = (await (await harness.post('/api/access', ANSWERS)).json()) as { pass: string };
    vi.spyOn(console, 'error').mockImplementation(() => {});
    vi.spyOn(console, 'warn').mockImplementation(() => {});
    vi.spyOn(harness.quota, method).mockRejectedValue(new Error('Durable Object reset'));
    const left = () => harness.sqlite.prepare('SELECT replies, extractions FROM access').get();
    return { ...harness, pass, left };
  }

  it('gives the reply back when counting it fails', async () => {
    answering();
    const { post, pass, left } = await failing('take');
    expect((await post('/api/chat', CHAT, { headers: bearer(pass) })).status).toBe(500);
    expect(left()).toEqual({ replies: 0, extractions: 0 });
  });

  it('gives the reply back when no provider answers and the counter cannot be refunded', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('down', { status: 500 })),
    );
    const { post, pass, left } = await failing('refund');
    expect((await post('/api/chat', CHAT, { headers: bearer(pass) })).status).toBe(500);
    expect(left()).toEqual({ replies: 0, extractions: 0 });
  });

  it('gives the extraction back when counting it fails', async () => {
    answering();
    const { post, pass, left, quota } = await failing('take');
    vi.mocked(quota.take).mockRestore();
    await (await post('/api/chat', CHAT, { headers: bearer(pass) })).text();
    vi.spyOn(quota, 'take').mockRejectedValue(new Error('Durable Object reset'));
    expect(
      (await post('/api/extract', { message: 'I live in Berlin' }, { headers: bearer(pass) })).status,
    ).toBe(500);
    expect(left()).toEqual({ replies: 1, extractions: 0 });
  });
});

describe('forms from IPv6 networks', () => {
  it('counts a /48 as one network, so its many /64s do not each get five forms', async () => {
    const { post } = setup();
    for (let i = 0; i < 5; i++) {
      expect((await post('/api/access', ANSWERS, { ip: `2001:db8:aa:${i}::1` })).status).toBe(201);
    }
    expect((await post('/api/access', ANSWERS, { ip: '2001:db8:aa:ff::1' })).status).toBe(429);
    expect((await post('/api/access', ANSWERS, { ip: '2001:db8:bb::1' })).status).toBe(201);
  });
});

describe('the configuration', () => {
  it('binds the database with its migrations, and schedules the clean-up daily', () => {
    const config = workerConfig.replace(/\/\/.*$/gm, '');
    expect(config).toMatch(/"binding":\s*"DB"/);
    expect(config).toMatch(/"database_name":\s*"privatmemo-access"/);
    expect(config).toMatch(/"migrations_dir":\s*"migrations"/);
    expect(config).toMatch(/"crons":\s*\[\s*"41 3 \* \* \*"\s*\]/);
    expect(config).toMatch(/"DAILY_MESSAGES_PER_PASS":\s*"20"/);
  });
});

describe('the daily clean-up', () => {
  it('deletes the answers older than twelve months', async () => {
    const { env, sqlite } = setup();
    const store = accessStore(env.DB);
    await store.add('old', ANSWERS, new Date(Date.now() - (RETENTION_DAYS + 1) * 86_400_000));
    await store.add('new', ANSWERS, new Date(Date.now() - (RETENTION_DAYS - 1) * 86_400_000));
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    const pending: Promise<unknown>[] = [];
    await worker.scheduled?.({} as never, env, {
      waitUntil: (p: Promise<unknown>) => pending.push(p),
    } as never);
    await Promise.all(pending);
    expect(sqlite.prepare('SELECT pass_hash FROM access').all()).toEqual([{ pass_hash: 'new' }]);
    expect(log).toHaveBeenCalledWith('access retention removed=1');
  });
});
