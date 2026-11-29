import { type ChatMessage, readProviderChunk, sseData, type TokenUsage } from '@privatmemo/core';

/** The subset of the environment that decides which providers are usable. */
export interface ProviderEnv {
  GROQ_API_KEY?: string;
  GROQ_MODEL?: string;
  CLOUDFLARE_ACCOUNT_ID?: string;
  CLOUDFLARE_AI_TOKEN?: string;
  WORKERS_AI_MODEL?: string;
  OPENROUTER_API_KEY?: string;
  OPENROUTER_MODEL?: string;
}

/** Every provider here speaks the OpenAI chat-completions protocol, so one client serves them all. */
export interface Provider {
  name: 'groq' | 'workers-ai' | 'openrouter';
  label: string;
  url: string;
  apiKey: string;
  model: string;
}

export interface ProviderStatus {
  name: Provider['name'];
  label: string;
  /** `ready`: key and model set. `no-model`: key set but no model id. `off`: no key. */
  state: 'ready' | 'no-model' | 'off';
  model?: string;
}

const has = (value: string | undefined): value is string => typeof value === 'string' && value.trim() !== '';

/** Providers in the order they are tried. The first one that starts writing a reply keeps it. */
export function providerStatus(env: ProviderEnv): ProviderStatus[] {
  const cloudflareKey = has(env.CLOUDFLARE_ACCOUNT_ID) && has(env.CLOUDFLARE_AI_TOKEN);
  const rows: { name: Provider['name']; label: string; key: boolean; model?: string }[] = [
    { name: 'groq', label: 'Groq', key: has(env.GROQ_API_KEY), model: env.GROQ_MODEL },
    { name: 'workers-ai', label: 'Cloudflare Workers AI', key: cloudflareKey, model: env.WORKERS_AI_MODEL },
    {
      name: 'openrouter',
      label: 'OpenRouter',
      key: has(env.OPENROUTER_API_KEY),
      model: env.OPENROUTER_MODEL,
    },
  ];
  return rows.map(({ name, label, key, model }) => {
    if (!key) return { name, label, state: 'off' };
    if (!has(model)) return { name, label, state: 'no-model' };
    return { name, label, state: 'ready', model: model.trim() };
  });
}

export function configuredProviders(env: ProviderEnv): Provider[] {
  const account = (env.CLOUDFLARE_ACCOUNT_ID ?? '').trim();
  const urls: Record<Provider['name'], string> = {
    groq: 'https://api.groq.com/openai/v1/chat/completions',
    'workers-ai': `https://api.cloudflare.com/client/v4/accounts/${account}/ai/v1/chat/completions`,
    openrouter: 'https://openrouter.ai/api/v1/chat/completions',
  };
  const keys: Record<Provider['name'], string | undefined> = {
    groq: env.GROQ_API_KEY,
    'workers-ai': env.CLOUDFLARE_AI_TOKEN,
    openrouter: env.OPENROUTER_API_KEY,
  };
  return providerStatus(env)
    .filter((status) => status.state === 'ready')
    .map((status) => ({
      name: status.name,
      label: status.label,
      url: urls[status.name],
      apiKey: (keys[status.name] ?? '').trim(),
      model: status.model ?? '',
    }));
}

/**
 * Why a provider could not be used. `status` is the HTTP status, or 0 when
 * there was none (network failure, timeout). `reason` is a fixed label chosen
 * here: the provider's own error text is never kept, because it can echo the prompt.
 */
export class ProviderError extends Error {
  readonly provider: string;
  readonly status: number;
  readonly reason: string;

  constructor(provider: string, status: number, reason: string) {
    super(`${provider}: ${reason}`);
    this.name = 'ProviderError';
    this.provider = provider;
    this.status = status;
    this.reason = reason;
  }
}

export interface CallOptions {
  maxTokens: number;
  temperature: number;
  /** Give up if the provider has not sent response headers within this time. */
  connectTimeoutMs?: number;
  /** Give up if no reply text has arrived within this time after the headers. */
  firstTextTimeoutMs?: number;
  /** Give up if a reply that has started goes quiet for this long. */
  idleTimeoutMs?: number;
  /** Give up on a non-streaming call that has not finished within this time. */
  totalTimeoutMs?: number;
}

const TIMEOUT = Symbol('timeout');

/** Resolves with the promise's value, or with `TIMEOUT` if it takes longer than `ms`. */
function orTimeout<T>(promise: Promise<T>, ms: number): Promise<T | typeof TIMEOUT> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => resolve(TIMEOUT), ms);
    promise.then(
      (value) => {
        clearTimeout(timer);
        resolve(value);
      },
      (error) => {
        clearTimeout(timer);
        reject(error);
      },
    );
  });
}

function request(provider: Provider, body: unknown, signal: AbortSignal): Promise<Response> {
  return fetch(provider.url, {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: `Bearer ${provider.apiKey}` },
    body: JSON.stringify(body),
    signal,
  });
}

function payload(
  provider: Provider,
  messages: readonly ChatMessage[],
  options: CallOptions,
  stream: boolean,
) {
  return {
    model: provider.model,
    messages,
    stream,
    max_tokens: options.maxTokens,
    temperature: options.temperature,
  };
}

export interface OpenedStream {
  provider: Provider;
  /**
   * The model that is answering, as the provider names it. A router such as OpenRouter's free tier picks
   * the model itself, so this can differ from the configured id, which is used when the provider says nothing.
   */
  model: string;
  /** Text deltas as the model writes them. Throws a `ProviderError` if the reply breaks off or goes quiet. */
  deltas: AsyncGenerator<string>;
  /** Filled in once the stream ends, if the provider reported token counts. */
  usage: () => TokenUsage | undefined;
}

/** What a model name may look like. The name comes from outside and is shown in the app, so anything else is ignored. */
const MODEL_NAME = /^[\w@.:/-]{1,120}$/;

/** Opens one provider's stream and waits until it has produced its first piece of reply text. */
async function openOne(
  provider: Provider,
  messages: readonly ChatMessage[],
  options: CallOptions,
): Promise<OpenedStream> {
  const { connectTimeoutMs = 15_000, firstTextTimeoutMs = 15_000, idleTimeoutMs = 30_000 } = options;
  const controller = new AbortController();
  const fail = (status: number, reason: string) => {
    controller.abort();
    return new ProviderError(provider.name, status, reason);
  };

  let response: Response | typeof TIMEOUT;
  try {
    response = await orTimeout(
      request(provider, payload(provider, messages, options, true), controller.signal),
      connectTimeoutMs,
    );
  } catch {
    throw fail(0, 'network error');
  }
  if (response === TIMEOUT) throw fail(0, 'no response in time');
  if (!response.ok) {
    void response.body?.cancel().catch(() => {});
    throw fail(response.status, 'refused');
  }
  if (!response.body) throw fail(response.status, 'empty response');

  const events = sseData(response.body)[Symbol.asyncIterator]();
  let usage: TokenUsage | undefined;
  let finished = false;
  let answeredBy: string | undefined;

  /** The next piece of text, or null when the provider says the reply is complete. */
  const nextText = async (timeoutMs: number): Promise<string | null> => {
    for (;;) {
      let next: IteratorResult<string> | typeof TIMEOUT;
      try {
        next = await orTimeout(events.next(), timeoutMs);
      } catch {
        throw fail(0, 'connection lost');
      }
      if (next === TIMEOUT) throw fail(0, 'went quiet');
      if (next.done) return null;
      const chunk = readProviderChunk(next.value);
      if (chunk.error) throw fail(response.status, 'error during reply');
      if (chunk.usage) usage = chunk.usage;
      if (!answeredBy && chunk.model && MODEL_NAME.test(chunk.model)) answeredBy = chunk.model;
      if (chunk.text) return chunk.text;
      if (chunk.finished) {
        finished = true;
        return null;
      }
    }
  };

  // A provider only "has" the reply once it has written some of it. A 200 with an
  // empty body, or an error as the first event, counts as that provider failing.
  const first = await nextText(firstTextTimeoutMs);
  if (first === null) throw fail(response.status, 'empty reply');

  const deltas = (async function* () {
    yield first;
    for (;;) {
      const text = await nextText(idleTimeoutMs);
      if (text === null) break;
      yield text;
    }
    // Ending without the completion marker means the reply was cut off.
    if (!finished) throw fail(response.status, 'ended early');
  })();

  // The name is taken from the chunks read so far, up to the first piece of text. OpenAI-compatible
  // streams are documented to carry `model` in every chunk; if a provider only names it later, the
  // configured id is reported instead. This has not been checked against a live provider yet.
  return { provider, model: answeredBy ?? provider.model, deltas, usage: () => usage };
}

/**
 * Tries each provider in order and returns the first one that starts writing a
 * reply. Falling back is only possible until then: once a provider has written
 * its first piece of text, the reply is committed to it.
 */
export async function openChatStream(
  providers: readonly Provider[],
  messages: readonly ChatMessage[],
  options: CallOptions,
): Promise<{ stream: OpenedStream | null; failures: ProviderError[] }> {
  const failures: ProviderError[] = [];
  for (const provider of providers) {
    try {
      return { stream: await openOne(provider, messages, options), failures };
    } catch (error) {
      failures.push(
        error instanceof ProviderError ? error : new ProviderError(provider.name, 0, 'unexpected error'),
      );
    }
  }
  return { stream: null, failures };
}

/** One non-streaming completion, with the same fallback order. Used for memory extraction. */
export async function completeOnce(
  providers: readonly Provider[],
  messages: readonly ChatMessage[],
  options: CallOptions,
): Promise<{ result: { text: string; provider: Provider } | null; failures: ProviderError[] }> {
  const { totalTimeoutMs = 20_000 } = options;
  const failures: ProviderError[] = [];

  for (const provider of providers) {
    const controller = new AbortController();
    const fail = (status: number, reason: string) => {
      controller.abort();
      failures.push(new ProviderError(provider.name, status, reason));
    };
    try {
      // One deadline for the whole call, headers and body together.
      const read = async () => {
        const response = await request(
          provider,
          payload(provider, messages, options, false),
          controller.signal,
        );
        if (!response.ok) {
          void response.body?.cancel().catch(() => {});
          return { status: response.status };
        }
        const data = (await response.json()) as { choices?: { message?: { content?: unknown } }[] };
        return { status: response.status, text: data.choices?.[0]?.message?.content };
      };
      const outcome = await orTimeout(read(), totalTimeoutMs);
      if (outcome === TIMEOUT) fail(0, 'no answer in time');
      else if (typeof outcome.text === 'string')
        return { result: { text: outcome.text, provider }, failures };
      else fail(outcome.status, outcome.status >= 400 ? 'refused' : 'no text in answer');
    } catch {
      fail(0, 'network error');
    }
  }
  return { result: null, failures };
}
