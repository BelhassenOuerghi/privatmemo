import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  chatRequestSchema,
  extractRequestSchema,
  isAllowedOrigin,
  json,
  nextReset,
  parseLimit,
  readJson,
  subscriberKey,
  utcDay,
} from '../src/http';
import {
  type AiBinding,
  completeOnce,
  configuredProviders,
  openChatStream,
  providerStatus,
} from '../src/providers';
import workerConfig from '../wrangler.jsonc?raw';

/**
 * A stand-in for the Workers AI binding that takes its answers from the stubbed `fetch`, like the two
 * providers reached over HTTP. A test can then script all three providers as one list, in the order
 * they are tried. The tests of the binding itself, further down, use stand-ins of their own.
 */
const AI: AiBinding = {
  run: (_model, _inputs, { signal }) => fetch('binding:workers-ai', { signal }),
};

const ALL_KEYS = {
  GROQ_API_KEY: 'gk',
  GROQ_MODEL: 'groq-model',
  AI,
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

  it('reaches Workers AI through its binding, with no key', () => {
    expect(providerStatus({ AI, WORKERS_AI_MODEL: ' @cf/some/model ' })[1]).toEqual({
      name: 'workers-ai',
      label: 'Cloudflare Workers AI',
      state: 'ready',
      model: '@cf/some/model',
    });
    expect(providerStatus({ WORKERS_AI_MODEL: '@cf/some/model' })[1]?.state).toBe('off');
    // An empty model id is how Workers AI is turned off where the binding cannot work, as in the browser tests.
    expect(providerStatus({ AI, WORKERS_AI_MODEL: '' })[1]?.state).toBe('no-model');
    expect(configuredProviders({ AI, WORKERS_AI_MODEL: '' })).toEqual([]);
  });

  it('lists ready providers in fallback order, each with its model id', () => {
    const providers = configuredProviders({ ...ALL_KEYS, OPENROUTER_MODEL: ' openrouter/free ' });
    expect(providers.map((p) => [p.name, p.model])).toEqual([
      ['groq', 'groq-model'],
      ['workers-ai', '@cf/some/model'],
      ['openrouter', 'openrouter/free'],
    ]);
    expect(configuredProviders({ GROQ_API_KEY: 'k' })).toEqual([]);
  });

  it('sends a key without the spaces it may have been stored with', async () => {
    const fetchMock = vi.fn(async () => sseResponse([delta('ok'), '[DONE]']));
    vi.stubGlobal('fetch', fetchMock);
    await openChatStream(
      configuredProviders({ GROQ_API_KEY: ' gk\n', GROQ_MODEL: 'groq-model' }),
      [{ role: 'user', content: 'Hi' }],
      { maxTokens: 5, temperature: 0 },
    );
    const [, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(new Headers(init.headers).get('authorization')).toBe('Bearer gk');
  });

  it('finds its binding declared in the Worker configuration, under the name the code reads', () => {
    // `env.AI` only exists on a deployed Worker if wrangler.jsonc declares it. Nothing else would notice
    // if it were renamed or removed: the app would quietly go back to scripted replies.
    expect(workerConfig).toMatch(/^\s*"ai":\s*\{\s*"binding":\s*"AI"/m);
  });

  it('never exposes keys in the status', () => {
    expect(JSON.stringify(providerStatus(ALL_KEYS))).not.toMatch(/"gk"|"ok"/);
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
    expect(failures.map((f) => [f.provider, f.status, f.reason])).toEqual([
      ['groq', 429, 'refused'],
      ['workers-ai', 0, 'request failed'],
    ]);

    // Each provider was asked in turn, the two over HTTP at their own address with their own key.
    const calls = fetchMock.mock.calls as unknown as [string, RequestInit][];
    expect(calls.map(([url]) => url)).toEqual([
      'https://api.groq.com/openai/v1/chat/completions',
      'binding:workers-ai',
      'https://openrouter.ai/api/v1/chat/completions',
    ]);
    const last = calls[2]?.[1] ?? {};
    expect(new Headers(last.headers).get('authorization')).toBe('Bearer ok');
    expect(JSON.parse(String(last.body))).toMatchObject({ model: 'openrouter/free', stream: true });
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

describe('when a provider answers but does not deliver', () => {
  const messages = [{ role: 'user' as const, content: 'Hi' }];
  const quick = {
    maxTokens: 50,
    temperature: 0,
    connectTimeoutMs: 40,
    firstTextTimeoutMs: 40,
    idleTimeoutMs: 40,
  };

  /** A 200 response that sends the given lines and then never sends anything else and never closes. */
  function stalled(lines: string[]): Response {
    const encoder = new TextEncoder();
    return new Response(
      new ReadableStream<Uint8Array>({
        start(controller) {
          for (const line of lines) controller.enqueue(encoder.encode(`data: ${line}\n\n`));
        },
      }),
      { status: 200 },
    );
  }

  it('falls back when the first provider answers 200 with an empty reply', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(sseResponse([]))
        .mockResolvedValueOnce(sseResponse([delta('ok'), '[DONE]'])),
    );
    const { stream, failures } = await openChatStream(configuredProviders(ALL_KEYS), messages, quick);
    expect(stream?.provider.name).toBe('workers-ai');
    expect(failures.map((f) => [f.provider, f.reason])).toEqual([['groq', 'empty reply']]);
  });

  it('falls back when the first thing a provider sends is an error', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(
          sseResponse([JSON.stringify({ error: { message: 'the prompt was: secret' } })]),
        )
        .mockResolvedValueOnce(sseResponse([delta('ok'), '[DONE]'])),
    );
    const { stream, failures } = await openChatStream(configuredProviders(ALL_KEYS), messages, quick);
    expect(stream?.provider.name).toBe('workers-ai');
    // The provider's own message is never kept: it can echo the prompt.
    expect(JSON.stringify(failures.map((f) => [f.message, f.reason]))).not.toContain('secret');
  });

  it('skips a provider that never sends headers, and one that sends headers but no text', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockReturnValueOnce(new Promise(() => {}))
        .mockResolvedValueOnce(stalled([]))
        .mockResolvedValueOnce(sseResponse([delta('ok'), '[DONE]'])),
    );
    const { stream, failures } = await openChatStream(configuredProviders(ALL_KEYS), messages, quick);
    expect(stream?.provider.name).toBe('openrouter');
    expect(failures.map((f) => f.reason)).toEqual(['no response in time', 'went quiet']);
  });

  it('reports a reply that goes quiet half-way instead of waiting forever', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => stalled([delta('Half')])),
    );
    const { stream } = await openChatStream(configuredProviders(ALL_KEYS), messages, quick);
    const received: string[] = [];
    await expect(
      (async () => {
        for await (const part of stream?.deltas ?? []) received.push(part);
      })(),
    ).rejects.toMatchObject({ reason: 'went quiet' });
    expect(received).toEqual(['Half']);
  });

  it('reports a reply that ends without the completion marker as cut off', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => sseResponse([delta('Half')])),
    );
    const { stream } = await openChatStream(configuredProviders(ALL_KEYS), messages, quick);
    await expect(
      (async () => {
        for await (const _part of stream?.deltas ?? []) {
          // drain
        }
      })(),
    ).rejects.toMatchObject({ reason: 'ended early' });
  });

  it('gives up on a non-streaming call whose body never arrives', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => stalled([])),
    );
    const { result, failures } = await completeOnce(configuredProviders(ALL_KEYS), messages, {
      maxTokens: 50,
      temperature: 0,
      totalTimeoutMs: 40,
    });
    expect(result).toBeNull();
    expect(failures.map((f) => f.reason)).toEqual([
      'no answer in time',
      'no answer in time',
      'no answer in time',
    ]);
  });
});

describe('Workers AI through its binding', () => {
  const messages = [{ role: 'user' as const, content: 'Say hello to Alex.' }];
  const options = { maxTokens: 40, temperature: 0.2 };
  // The spaces around the id are there on purpose: the id that is sent must be the trimmed one.
  const withBinding = (run: AiBinding['run']) => ({ AI: { run }, WORKERS_AI_MODEL: ' @cf/some/model ' });

  /**
   * What the binding streamed for this prompt on 2026-11-30, reduced to the fields that are read here.
   * It differs from the plainest stream of this protocol in three ways. Every event carries token
   * counts, and only the last one carries the totals. The totals come after the finish reason, in events
   * without choices. And the model is named by another id than the one that was asked for.
   */
  const RECORDED = [
    '{"model":"@cf/meta/llama-3.3-70b-instruct-sd","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}],"usage":{"prompt_tokens":47,"completion_tokens":0,"total_tokens":47},"response":""}',
    '{"model":"@cf/meta/llama-3.3-70b-instruct-sd","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}],"usage":{"prompt_tokens":0,"completion_tokens":1,"total_tokens":1},"response":"Hello"}',
    '{"model":"@cf/meta/llama-3.3-70b-instruct-sd","choices":[{"index":0,"delta":{"content":" Alex"},"finish_reason":null}],"usage":{"prompt_tokens":0,"completion_tokens":1,"total_tokens":1},"response":" Alex"}',
    '{"model":"@cf/meta/llama-3.3-70b-instruct-sd","choices":[{"index":0,"delta":{"content":"."},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":2,"total_tokens":2},"response":"."}',
    '{"model":"@cf/meta/llama-3.3-70b-instruct-sd","choices":[],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}',
    '{"usage":{"prompt_tokens":47,"completion_tokens":4,"total_tokens":51},"response":""}',
    '[DONE]',
  ];

  it('asks the binding for the raw response, and never uses the network itself', async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal('fetch', fetchMock);
    const run = vi.fn<AiBinding['run']>(async () => sseResponse(RECORDED));

    const { stream } = await openChatStream(configuredProviders(withBinding(run)), messages, options);
    expect(stream?.provider.name).toBe('workers-ai');
    // It is the only provider here, so the last in line: it is left to queue the request.
    expect(run).toHaveBeenCalledExactlyOnceWith(
      '@cf/some/model',
      { messages, stream: true, max_tokens: 40, temperature: 0.2 },
      { returnRawResponse: true, signal: expect.any(AbortSignal) },
    );
    expect(run.mock.calls[0]?.[2]).not.toHaveProperty('rejectIfBusy');
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('asks a busy model to refuse at once only when a later provider is ready to take over', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('down', { status: 500 })),
    );
    /** What the binding was given for a reply and then for an extraction, next to these other settings. */
    const given = async (others: Record<string, string>) => {
      const run = vi.fn<AiBinding['run']>(async () => sseResponse(RECORDED));
      const providers = configuredProviders({ ...withBinding(run), ...others });
      await openChatStream(providers, messages, options);
      await completeOnce(providers, messages, options);
      expect(run.mock.calls.map((call) => call[1].stream)).toEqual([true, false]);
      return run.mock.calls.map((call) => call[2]);
    };
    const asked = { returnRawResponse: true, rejectIfBusy: true, signal: expect.any(AbortSignal) };
    const notAsked = { returnRawResponse: true, signal: expect.any(AbortSignal) };
    const neither = (calls: unknown[]) => {
      expect(calls).toEqual([notAsked, notAsked]);
      for (const call of calls) expect(call).not.toHaveProperty('rejectIfBusy');
    };

    // A later provider with a key and a model id can take over, for a reply and for an extraction alike.
    expect(await given({ OPENROUTER_API_KEY: 'ok', OPENROUTER_MODEL: 'openrouter/free' })).toEqual([
      asked,
      asked,
    ]);
    // A provider that is tried before it cannot take over from it.
    neither(await given({ GROQ_API_KEY: 'gk', GROQ_MODEL: 'groq-model' }));
    // Neither can a later one that has a key and no model id,
    neither(await given({ OPENROUTER_API_KEY: 'ok', OPENROUTER_MODEL: '' }));
    // or a model id and no key. That is what this repository's own configuration sets.
    neither(await given({ OPENROUTER_MODEL: 'openrouter/free' }));
  });

  it('reads the stream the binding really sends: its text, the model it names and the total token counts', async () => {
    const run: AiBinding['run'] = async () => sseResponse(RECORDED);
    const { stream } = await openChatStream(configuredProviders(withBinding(run)), messages, options);
    let text = '';
    for await (const part of stream?.deltas ?? []) text += part;
    expect(text).toBe('Hello Alex.');
    expect(stream?.model).toBe('@cf/meta/llama-3.3-70b-instruct-sd');
    expect(stream?.usage()).toEqual({ promptTokens: 47, completionTokens: 4 });
  });

  it('reads a completion that is not streamed, which is how memories are extracted', async () => {
    const run = vi.fn<AiBinding['run']>(async () =>
      Response.json({
        model: '@cf/meta/llama-3.3-70b-instruct-sd',
        choices: [
          { index: 0, message: { role: 'assistant', content: 'Hello Alex.' }, finish_reason: 'stop' },
        ],
        usage: { prompt_tokens: 47, completion_tokens: 4, total_tokens: 51 },
        response: 'Hello Alex.',
      }),
    );
    const { result } = await completeOnce(configuredProviders(withBinding(run)), messages, options);
    expect(result?.text).toBe('Hello Alex.');
    expect(run.mock.calls[0]?.[1]).toMatchObject({ stream: false });
  });

  it('moves on when the binding refuses, and when it throws', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => sseResponse([delta('from the next provider'), '[DONE]'])),
    );
    const next = { OPENROUTER_API_KEY: 'ok', OPENROUTER_MODEL: 'openrouter/free' };

    // A refusal comes back as a status. This is what a busy model answered, asked not to queue the request.
    const busy = {
      name: 'AiError',
      internalCode: 3040,
      httpCode: 429,
      message: 'AiError: AiError: Capacity temporarily exceeded, please try again.',
      description: 'Capacity temporarily exceeded, please try again.',
    };
    const refusing: AiBinding['run'] = async () => Response.json(busy, { status: 429 });
    const refused = await openChatStream(
      configuredProviders({ ...withBinding(refusing), ...next }),
      messages,
      options,
    );
    expect(refused.stream?.provider.name).toBe('openrouter');
    expect(refused.failures.map((f) => [f.provider, f.status, f.reason])).toEqual([
      ['workers-ai', 429, 'refused'],
    ]);

    // Run without a connection to Cloudflare, the binding throws. Its message is not kept.
    const throwing: AiBinding['run'] = async () => {
      throw new Error('Binding AI needs to be run remotely');
    };
    const thrown = await openChatStream(
      configuredProviders({ ...withBinding(throwing), ...next }),
      messages,
      options,
    );
    expect(thrown.stream?.provider.name).toBe('openrouter');
    expect(thrown.failures.map((f) => [f.provider, f.status, f.reason])).toEqual([
      ['workers-ai', 0, 'request failed'],
    ]);
    expect(JSON.stringify(thrown.failures.map((f) => f.message))).not.toContain('remotely');

    // The same when memories are extracted, which is not streamed.
    const fetchMock = vi.fn(
      async () => new Response(JSON.stringify({ choices: [{ message: { content: 'extracted' } }] })),
    );
    vi.stubGlobal('fetch', fetchMock);
    const once = await completeOnce(
      configuredProviders({ ...withBinding(throwing), ...next }),
      messages,
      options,
    );
    expect(once.result?.text).toBe('extracted');
    expect(once.failures.map((f) => [f.provider, f.status, f.reason])).toEqual([
      ['workers-ai', 0, 'request failed'],
    ]);
    expect(JSON.stringify(once.failures.map((f) => f.message))).not.toContain('remotely');
  });

  it('aborts a call the binding does not answer in time', async () => {
    let signal: AbortSignal | undefined;
    const silent: AiBinding['run'] = (_model, _inputs, given) => {
      signal = given.signal;
      return new Promise(() => {});
    };
    const { stream, failures } = await openChatStream(configuredProviders(withBinding(silent)), messages, {
      ...options,
      connectTimeoutMs: 40,
    });
    expect(stream).toBeNull();
    expect(failures.map((f) => f.reason)).toEqual(['no response in time']);
    expect(signal?.aborted).toBe(true);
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
    const { result, failures } = await completeOnce(configuredProviders(ALL_KEYS), messages, options);
    expect(result?.text).toBe('{"memories":[]}');
    expect(result?.provider.name).toBe('workers-ai');
    expect(failures.map((f) => [f.provider, f.status])).toEqual([['groq', 500]]);
  });

  it('returns null when nobody answers with text', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(
        async () =>
          new Response(JSON.stringify({ choices: [{ message: { content: null } }] }), { status: 200 }),
      ),
    );
    const { result, failures } = await completeOnce(configuredProviders(ALL_KEYS), messages, options);
    expect(result).toBeNull();
    expect(failures).toHaveLength(3);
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
    // Only the id and the text of a known memory are kept; anything else a client sends is dropped.
    const extra = extractRequestSchema.safeParse({
      message: 'x',
      known: [{ id: 'a', text: 't', type: 'fact', attribute: 'location', importance: 1 }],
    });
    expect(extra.success && extra.data.known).toEqual([{ id: 'a', text: 't' }]);
    expect(extractRequestSchema.safeParse({ message: 'x', known: [{ id: 'a' }] }).success).toBe(false);
  });

  it('reads JSON bodies and refuses broken ones', async () => {
    const request = (body: string) => new Request('https://example.test/api/chat', { method: 'POST', body });
    expect(await readJson(request('{"a":1}'))).toEqual({ ok: true, value: { a: 1 } });
    expect(await readJson(request('{broken'))).toEqual({ ok: false, status: 400 });
    expect(await readJson(new Request('https://example.test/api/chat', { method: 'POST' }))).toEqual({
      ok: false,
      status: 400,
    });
  });

  it('refuses an oversized body by its declared length, without reading it', async () => {
    const request = new Request('https://example.test/api/chat', {
      method: 'POST',
      body: 'x'.repeat(1000),
      headers: { 'content-length': '100000000' },
    });
    expect(await readJson(request, 64_000)).toEqual({ ok: false, status: 413 });
    expect(request.bodyUsed).toBe(false);
  });

  it('stops reading as soon as the limit is passed, and counts bytes, not characters', async () => {
    const encoder = new TextEncoder();
    let sent = 0;
    const endless = new ReadableStream<Uint8Array>({
      pull(controller) {
        sent += 1;
        controller.enqueue(encoder.encode('x'.repeat(1000)));
      },
    });
    const streamed = new Request('https://example.test/api/chat', {
      method: 'POST',
      body: endless,
      duplex: 'half',
    } as RequestInit);
    expect(await readJson(streamed, 10_000)).toEqual({ ok: false, status: 413 });
    expect(sent).toBeLessThan(20);

    // 30,000 euro signs are 30,000 characters but 90,000 bytes.
    const wide = new Request('https://example.test/api/chat', {
      method: 'POST',
      body: JSON.stringify({ a: '€'.repeat(30_000) }),
    });
    expect(await readJson(wide, 64_000)).toEqual({ ok: false, status: 413 });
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
  it('parses limits strictly, and lets zero mean "allow nothing"', () => {
    expect(parseLimit('25', 60)).toBe(25);
    expect(parseLimit(' 25 ', 60)).toBe(25);
    expect(parseLimit('0', 3000)).toBe(0);
    expect(parseLimit(undefined, 60)).toBe(60);
    expect(parseLimit('', 60)).toBe(60);
    expect(parseLimit('zero', 60)).toBe(60);
    expect(parseLimit('-3', 60)).toBe(60);
    expect(parseLimit('1e3', 3000)).toBe(3000);
    expect(parseLimit('12abc', 3000)).toBe(3000);
  });

  it('counts one IPv6 subscriber as one visitor', () => {
    expect(subscriberKey('203.0.113.7')).toBe('203.0.113.7');
    expect(subscriberKey('::ffff:203.0.113.7')).toBe('203.0.113.7');
    expect(subscriberKey(null)).toBe('local');
    expect(subscriberKey('  ')).toBe('local');

    const first = subscriberKey('2001:db8:aaaa:bbbb::1');
    expect(first).toBe('2001:db8:aaaa:bbbb::/64');
    expect(subscriberKey('2001:db8:aaaa:bbbb::14')).toBe(first);
    expect(subscriberKey('2001:0DB8:AAAA:BBBB:1:2:3:4')).toBe(first);
    expect(subscriberKey('2001:db8:aaaa:cccc::1')).not.toBe(first);
    expect(subscriberKey('2001:db8::1')).toBe('2001:db8:0:0::/64');
    expect(subscriberKey('::1')).toBe('0:0:0:0::/64');

    // Cut to a /48 when asked, as for access forms. An IPv4 address stays whole.
    expect(subscriberKey('2001:db8:aaaa:bbbb::1', 3)).toBe('2001:db8:aaaa::/48');
    expect(subscriberKey('2001:db8:aaaa:cccc::1', 3)).toBe('2001:db8:aaaa::/48');
    expect(subscriberKey('203.0.113.7', 3)).toBe('203.0.113.7');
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
