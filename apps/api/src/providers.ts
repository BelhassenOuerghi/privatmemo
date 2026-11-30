import { type ChatMessage, readProviderChunk, sseData, type TokenUsage } from '@privatmemo/core';

/** What is sent to a provider. Every provider here speaks the OpenAI chat-completions protocol. */
export interface ChatRequest {
  messages: readonly ChatMessage[];
  stream: boolean;
  max_tokens: number;
  temperature: number;
}

/**
 * The part of the Workers AI binding that is used here. Asked for the raw response, the binding answers
 * like the providers reached over HTTP: a chat completion as JSON, or as server-sent events when it
 * streams, and a refusal as a status. Checked against the binding itself: a model it does not know comes
 * back as 400 and a busy one, asked not to queue the request, as 429. It throws when the request is
 * aborted or when it is run without a connection to Cloudflare.
 *
 * `rejectIfBusy` is documented by Cloudflare but is not in the installed types of the binding, so the
 * compiler checks its spelling against this interface only.
 */
export interface AiBinding {
  run(
    model: string,
    inputs: ChatRequest,
    options: { returnRawResponse: true; rejectIfBusy?: true; signal: AbortSignal },
  ): Promise<Response>;
}

/** The subset of the environment that decides which providers are usable. */
export interface ProviderEnv {
  GROQ_API_KEY?: string;
  GROQ_MODEL?: string;
  /** Workers AI is reached through the Worker's own binding, so it has no key. */
  AI?: AiBinding;
  WORKERS_AI_MODEL?: string;
  OPENROUTER_API_KEY?: string;
  OPENROUTER_MODEL?: string;
}

type Send = (request: ChatRequest, signal: AbortSignal) => Promise<Response>;

export interface Provider {
  name: 'groq' | 'workers-ai' | 'openrouter';
  label: string;
  model: string;
  /** Sends one request and resolves with the provider's response, whatever its status. */
  send: Send;
}

export interface ProviderStatus {
  name: Provider['name'];
  label: string;
  /**
   * `ready`: it is configured, with a way to reach it and a model id. `no-model`: no model id is set.
   * `off`: there is no way to reach it, because its key is missing or, for Workers AI, its binding.
   *
   * None of these says that the provider works. That is only known when it is called: a key can be
   * wrong, and the binding exists but cannot answer when the Worker runs without a connection to Cloudflare.
   */
  state: 'ready' | 'no-model' | 'off';
  model?: string;
}

const has = (value: string | undefined): value is string => typeof value === 'string' && value.trim() !== '';

/**
 * How to reach a provider once its model is chosen. `takeover` says whether a later provider is ready to
 * answer in its place.
 */
type Connect = (model: string, takeover: boolean) => Send;

/** A provider reached over HTTPS with a key. */
const overHttp =
  (url: string, apiKey: string): Connect =>
  (model) =>
  (request, signal) =>
    fetch(url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: `Bearer ${apiKey.trim()}` },
      body: JSON.stringify({ model, ...request }),
      signal,
    });

/**
 * Workers AI through the Worker's binding: there is no key to send, and none to store.
 *
 * A busy model holds a request in a queue unless it is asked not to. When a later provider is ready to
 * take over, the model is asked to refuse at once, so that provider is tried while the visitor is still
 * waiting. The last provider in line is left to queue the request: nobody can answer in its place, and a
 * late reply is better than none.
 */
const overBinding =
  (ai: AiBinding): Connect =>
  (model, takeover) =>
  (request, signal) =>
    ai.run(
      model,
      request,
      takeover
        ? { returnRawResponse: true, rejectIfBusy: true, signal }
        : { returnRawResponse: true, signal },
    );

interface Candidate {
  name: Provider['name'];
  label: string;
  model: string | undefined;
  /** How to reach it, or null when there is no way to: no key, or for Workers AI no binding. */
  connect: Connect | null;
}

/** Providers in the order they are tried. The first one that starts writing a reply keeps it. */
function candidates(env: ProviderEnv): Candidate[] {
  return [
    {
      name: 'groq',
      label: 'Groq',
      model: env.GROQ_MODEL,
      connect: has(env.GROQ_API_KEY)
        ? overHttp('https://api.groq.com/openai/v1/chat/completions', env.GROQ_API_KEY)
        : null,
    },
    {
      name: 'workers-ai',
      label: 'Cloudflare Workers AI',
      model: env.WORKERS_AI_MODEL,
      connect: env.AI ? overBinding(env.AI) : null,
    },
    {
      name: 'openrouter',
      label: 'OpenRouter',
      model: env.OPENROUTER_MODEL,
      connect: has(env.OPENROUTER_API_KEY)
        ? overHttp('https://openrouter.ai/api/v1/chat/completions', env.OPENROUTER_API_KEY)
        : null,
    },
  ];
}

export function providerStatus(env: ProviderEnv): ProviderStatus[] {
  return candidates(env).map(({ name, label, model, connect }) => {
    if (!connect) return { name, label, state: 'off' };
    if (!has(model)) return { name, label, state: 'no-model' };
    return { name, label, state: 'ready', model: model.trim() };
  });
}

export function configuredProviders(env: ProviderEnv): Provider[] {
  const ready = candidates(env).flatMap(({ name, label, model, connect }) =>
    connect && has(model) ? [{ name, label, model: model.trim(), connect }] : [],
  );
  return ready.map(({ name, label, model, connect }, index) => ({
    name,
    label,
    model,
    send: connect(model, index < ready.length - 1),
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

function chatRequest(messages: readonly ChatMessage[], options: CallOptions, stream: boolean): ChatRequest {
  return { messages, stream, max_tokens: options.maxTokens, temperature: options.temperature };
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
      provider.send(chatRequest(messages, options, true), controller.signal),
      connectTimeoutMs,
    );
  } catch {
    throw fail(0, 'request failed');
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
        const response = await provider.send(chatRequest(messages, options, false), controller.signal);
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
      fail(0, 'request failed');
    }
  }
  return { result: null, failures };
}
