import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  chatRequestSchema,
  extractRequestSchema,
  isAllowedOrigin,
  json,
  nextReset,
  parseLimit,
  readJson,
  utcDay,
} from '../src/http';
import { completeOnce, configuredProviders, openChatStream, providerStatus } from '../src/providers';

const ALL_KEYS = {
  GROQ_API_KEY: 'gk',
  GROQ_MODEL: 'groq-model',
  CLOUDFLARE_ACCOUNT_ID: 'acct',
  CLOUDFLARE_AI_TOKEN: 'ct',
  WORKERS_AI_MODEL: '@cf/some/model',
  OPENROUTER_API_KEY: 'ok',
  OPENROUTER_MODEL: 'openrouter/free',
};

function sseResponse(lines: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const line of lines) controller.enqueue(encoder.encode(`data: ${line}\n\n`));
      controller.close();
    },
  });
  return new Response(body, { status: 200 });
}

const delta = (text: string) => JSON.stringify({ choices: [{ delta: { content: text } }] });

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('provider configuration', () => {
  it('reports off, no-model and ready', () => {
    expect(providerStatus({}).map((p) => p.state)).toEqual(['off', 'off', 'off']);
    expect(providerStatus({ GROQ_API_KEY: 'k', GROQ_MODEL: '  ' })[0]).toEqual({
      name: 'groq',
      label: 'Groq',
      state: 'no-model',
    });
    expect(providerStatus(ALL_KEYS).map((p) => p.state)).toEqual(['ready', 'ready', 'ready']);
  });

  it('needs both the account id and the token for Workers AI', () => {
    const status = providerStatus({ CLOUDFLARE_AI_TOKEN: 't', WORKERS_AI_MODEL: 'm' });
    expect(status[1]?.state).toBe('off');
  });

  it('lists ready providers in fallback order with their endpoints', () => {
    const providers = configuredProviders(ALL_KEYS);
    expect(providers.map((p) => p.name)).toEqual(['groq', 'workers-ai', 'openrouter']);
    expect(providers[1]?.url).toBe(
      'https://api.cloudflare.com/client/v4/accounts/acct/ai/v1/chat/completions',
    );
    expect(providers[1]?.apiKey).toBe('ct');
    expect(configuredProviders({ GROQ_API_KEY: 'k' })).toEqual([]);
  });

  it('never exposes keys in the status', () => {
    expect(JSON.stringify(providerStatus(ALL_KEYS))).not.toMatch(/"gk"|"ct"|"ok"/);
  });
});

describe('openChatStream', () => {
  const messages = [{ role: 'user' as const, content: 'Hi' }];
  const options = { maxTokens: 50, temperature: 0 };

  it('streams deltas and usage from the first provider that accepts', async () => {
    const fetchMock = vi.fn(async () =>
      sseResponse([
        delta('Hel'),
        delta('lo'),
        JSON.stringify({ choices: [], usage: { prompt_tokens: 7, completion_tokens: 2 } }),
        '[DONE]',
      ]),
    );
    vi.stubGlobal('fetch', fetchMock);

    const { stream, failures } = await openChatStream(configuredProviders(ALL_KEYS), messages, options);
    expect(failures).toEqual([]);
    expect(stream?.provider.name).toBe('groq');
    let text = '';
    for await (const part of stream?.deltas ?? []) text += part;
    expect(text).toBe('Hello');
    expect(stream?.usage()).toEqual({ promptTokens: 7, completionTokens: 2 });

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('https://api.groq.com/openai/v1/chat/completions');
    expect((init.headers as Record<string, string>).authorization).toBe('Bearer gk');
    expect(JSON.parse(String(init.body))).toMatchObject({
      model: 'groq-model',
      stream: true,
      max_tokens: 50,
    });
  });

  it('falls back to the next provider when one is rate limited or unreachable', async () => {
    const fetchMock = vi
      .fn()
      .mockResolvedValueOnce(new Response('slow down', { status: 429 }))
      .mockRejectedValueOnce(new Error('connection reset'))
      .mockResolvedValueOnce(sseResponse([delta('ok'), '[DONE]']));
    vi.stubGlobal('fetch', fetchMock);

    const { stream, failures } = await openChatStream(configuredProviders(ALL_KEYS), messages, options);
    expect(stream?.provider.name).toBe('openrouter');
    expect(failures.map((f) => [f.provider, f.status])).toEqual([
      ['groq', 429],
      ['workers-ai', 0],
    ]);
  });

  it('returns no stream when every provider fails', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('down', { status: 503 })),
    );
    const { stream, failures } = await openChatStream(configuredProviders(ALL_KEYS), messages, options);
    expect(stream).toBeNull();
    expect(failures).toHaveLength(3);
  });
});

describe('completeOnce', () => {
  const messages = [{ role: 'user' as const, content: 'Hi' }];
  const options = { maxTokens: 50, temperature: 0 };

  it('returns the text of the first provider that answers', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(new Response('nope', { status: 500 }))
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ choices: [{ message: { content: '{"memories":[]}' } }] }), {
            status: 200,
          }),
        ),
    );
    const result = await completeOnce(configuredProviders(ALL_KEYS), messages, options);
    expect(result?.text).toBe('{"memories":[]}');
    expect(result?.provider.name).toBe('workers-ai');
  });

  it('returns null when nobody answers with text', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify({ choices: [{ message: { content: null } }] }), { status: 200 }),
      ),
    );
    expect(await completeOnce(configuredProviders(ALL_KEYS), messages, options)).toBeNull();
  });
});

describe('request validation', () => {
  it('accepts a normal chat request', () => {
    const body = {
      messages: [
        { role: 'system', content: 'You are Mira.' },
        { role: 'user', content: 'Hello' },
      ],
    };
    expect(chatRequestSchema.safeParse(body).success).toBe(true);
  });

  it.each([
    ['no messages', { messages: [] }],
    ['an unknown role', { messages: [{ role: 'tool', content: 'x' }] }],
    ['an empty message', { messages: [{ role: 'user', content: '' }] }],
    ['a message that is too long', { messages: [{ role: 'user', content: 'x'.repeat(6001) }] }],
    ['a conversation that does not end with the user', { messages: [{ role: 'assistant', content: 'Hi' }] }],
    [
      'a conversation that is too long in total',
      { messages: Array.from({ length: 5 }, () => ({ role: 'user', content: 'x'.repeat(5000) })) },
    ],
    ['something that is not an object', 'hello'],
  ])('rejects %s', (_name, body) => {
    expect(chatRequestSchema.safeParse(body).success).toBe(false);
  });

  it('defaults the list of known memories for extraction', () => {
    const parsed = extractRequestSchema.safeParse({ message: 'I moved to Berlin' });
    expect(parsed.success && parsed.data.known).toEqual([]);
    expect(extractRequestSchema.safeParse({ message: '' }).success).toBe(false);
    expect(
      extractRequestSchema.safeParse({ message: 'x', known: [{ id: 'a', text: 't', type: 'secret' }] })
        .success,
    ).toBe(false);
  });

  it('reads JSON bodies and refuses broken or oversized ones', async () => {
    const request = (body: string) => new Request('https://example.test/api/chat', { method: 'POST', body });
    expect(await readJson(request('{"a":1}'))).toEqual({ a: 1 });
    expect(await readJson(request('{broken'))).toBeUndefined();
    expect(await readJson(request(JSON.stringify({ a: 'x'.repeat(100) })), 50)).toBeUndefined();
  });
});

describe('origin check', () => {
  const url = 'https://privatmemo.example/api/chat';

  it('allows same-origin, local development and requests without an Origin header', () => {
    expect(isAllowedOrigin('https://privatmemo.example', url)).toBe(true);
    expect(isAllowedOrigin('http://localhost:5173', url)).toBe(true);
    expect(isAllowedOrigin('http://127.0.0.1:5173', url)).toBe(true);
    expect(isAllowedOrigin(null, url)).toBe(true);
  });

  it('refuses other sites and malformed origins', () => {
    expect(isAllowedOrigin('https://evil.example', url)).toBe(false);
    expect(isAllowedOrigin('https://privatmemo.example.evil.test', url)).toBe(false);
    expect(isAllowedOrigin('null', url)).toBe(false);
  });
});

describe('small helpers', () => {
  it('parses limits with a fallback', () => {
    expect(parseLimit('25', 60)).toBe(25);
    expect(parseLimit(undefined, 60)).toBe(60);
    expect(parseLimit('zero', 60)).toBe(60);
    expect(parseLimit('-3', 60)).toBe(60);
  });

  it('computes the quota day and its reset time in UTC', () => {
    const lateEvening = new Date('2026-11-29T23:59:30Z');
    expect(utcDay(lateEvening)).toBe('2026-11-29');
    expect(nextReset(lateEvening)).toBe('2026-11-30T00:00:00.000Z');
    expect(nextReset(new Date('2026-12-31T12:00:00Z'))).toBe('2027-01-01T00:00:00.000Z');
  });

  it('sends JSON that is never cached', async () => {
    const response = json({ error: 'quota' }, 429, { 'x-extra': '1' });
    expect(response.status).toBe(429);
    expect(response.headers.get('cache-control')).toBe('no-store');
    expect(response.headers.get('content-type')).toContain('application/json');
    expect(response.headers.get('x-extra')).toBe('1');
    expect(await response.json()).toEqual({ error: 'quota' });
  });
});
