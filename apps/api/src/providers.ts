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

/** Providers in the order they are tried. The first one that accepts the request writes the reply. */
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
  const urls: Record<Provider['name'], string> = {
    groq: 'https://api.groq.com/openai/v1/chat/completions',
    'workers-ai': `https://api.cloudflare.com/client/v4/accounts/${env.CLOUDFLARE_ACCOUNT_ID ?? ''}/ai/v1/chat/completions`,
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

export class ProviderError extends Error {
  readonly provider: string;
  readonly status: number;

  constructor(provider: string, status: number, message: string) {
    super(message);
    this.name = 'ProviderError';
    this.provider = provider;
    this.status = status;
  }
}

export interface CallOptions {
  maxTokens: number;
  temperature: number;
  /** Give up if the provider has not started answering within this time. */
  connectTimeoutMs?: number;
}

async function post(provider: Provider, body: unknown, connectTimeoutMs: number): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), connectTimeoutMs);
  try {
    const response = await fetch(provider.url, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: `Bearer ${provider.apiKey}` },
      body: JSON.stringify(body),
      signal: controller.signal,
    });
    if (!response.ok) {
      // Keep the provider's reason for the logs, but never forward it to the visitor verbatim.
      const detail = (await response.text().catch(() => '')).slice(0, 200);
      throw new ProviderError(provider.name, response.status, detail || response.statusText);
    }
    return response;
  } catch (error) {
    if (error instanceof ProviderError) throw error;
    throw new ProviderError(provider.name, 0, error instanceof Error ? error.message : 'network error');
  } finally {
    clearTimeout(timer);
  }
}

export interface OpenedStream {
  provider: Provider;
  /** Text deltas as the model writes them. */
  deltas: AsyncGenerator<string>;
  /** Filled in once the stream ends, if the provider reported token counts. */
  usage: () => TokenUsage | undefined;
}

/**
 * Tries each provider in order and returns the first stream that opens.
 * Falling back is only possible before the first byte: once a provider has
 * started writing, the reply is committed to it.
 */
export async function openChatStream(
  providers: readonly Provider[],
  messages: readonly ChatMessage[],
  options: CallOptions,
): Promise<
  { stream: OpenedStream; failures: ProviderError[] } | { stream: null; failures: ProviderError[] }
> {
  const failures: ProviderError[] = [];
  for (const provider of providers) {
    try {
      const response = await post(
        provider,
        {
          model: provider.model,
          messages,
          stream: true,
          max_tokens: options.maxTokens,
          temperature: options.temperature,
        },
        options.connectTimeoutMs ?? 15_000,
      );
      if (!response.body) throw new ProviderError(provider.name, response.status, 'empty response body');

      let usage: TokenUsage | undefined;
      const body = response.body;
      const deltas = (async function* () {
        for await (const payload of sseData(body)) {
          const chunk = readProviderChunk(payload);
          // A provider can fail after it has started answering; surface that instead of ending quietly.
          if (chunk.error) throw new ProviderError(provider.name, 0, chunk.error);
          if (chunk.usage) usage = chunk.usage;
          if (chunk.text) yield chunk.text;
          if (chunk.finished) return;
        }
      })();
      return { stream: { provider, deltas, usage: () => usage }, failures };
    } catch (error) {
      failures.push(
        error instanceof ProviderError ? error : new ProviderError(provider.name, 0, String(error)),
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
): Promise<{ text: string; provider: Provider } | null> {
  for (const provider of providers) {
    try {
      const response = await post(
        provider,
        {
          model: provider.model,
          messages,
          stream: false,
          max_tokens: options.maxTokens,
          temperature: options.temperature,
        },
        options.connectTimeoutMs ?? 15_000,
      );
      const data = (await response.json()) as { choices?: { message?: { content?: unknown } }[] };
      const text = data.choices?.[0]?.message?.content;
      if (typeof text === 'string') return { text, provider };
    } catch {
      // Try the next provider.
    }
  }
  return null;
}
