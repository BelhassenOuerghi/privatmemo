/**
 * Server-sent events, as used between the browser and the PrivatMemo API and
 * between the API and model providers. Shared so both ends parse the same way.
 */

/** Minimal shape of a byte stream, so this file needs neither DOM nor Node types. */
export interface ByteStream {
  getReader(): {
    read(): Promise<{ done: boolean; value?: Uint8Array }>;
    releaseLock(): void;
  };
}

declare const TextDecoder: new () => {
  decode(input?: Uint8Array, options?: { stream?: boolean }): string;
};

/** Yields the payload of every `data:` line in an event stream, in order. */
export async function* sseData(stream: ByteStream): AsyncGenerator<string> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline = buffer.indexOf('\n');
      while (newline !== -1) {
        const line = buffer.slice(0, newline).replace(/\r$/, '');
        buffer = buffer.slice(newline + 1);
        if (line.startsWith('data:')) yield line.slice(5).trimStart();
        newline = buffer.indexOf('\n');
      }
    }
    const tail = (buffer + decoder.decode()).trim();
    if (tail.startsWith('data:')) yield tail.slice(5).trimStart();
  } finally {
    reader.releaseLock();
  }
}

export interface TokenUsage {
  promptTokens: number;
  completionTokens: number;
}

/** The events the PrivatMemo API sends to the browser while a reply is written. */
export type ChatEvent =
  | { type: 'meta'; provider: string; providerLabel: string; model: string }
  | { type: 'delta'; text: string }
  | { type: 'done'; usage?: TokenUsage }
  | { type: 'error'; message: string };

export function encodeEvent(event: ChatEvent): string {
  return `data: ${JSON.stringify(event)}\n\n`;
}

const isText = (value: unknown): value is string => typeof value === 'string';

function readUsage(value: unknown): TokenUsage | undefined {
  if (typeof value !== 'object' || value === null) return undefined;
  const { promptTokens, completionTokens } = value as Record<string, unknown>;
  return typeof promptTokens === 'number' && typeof completionTokens === 'number'
    ? { promptTokens, completionTokens }
    : undefined;
}

/** Parses one event and checks its shape, so callers can use the fields without checking them again. */
export function decodeEvent(payload: string): ChatEvent | null {
  let value: unknown;
  try {
    value = JSON.parse(payload);
  } catch {
    return null;
  }
  if (typeof value !== 'object' || value === null) return null;
  const event = value as Record<string, unknown>;

  switch (event.type) {
    case 'meta':
      return isText(event.provider) && isText(event.providerLabel) && isText(event.model)
        ? { type: 'meta', provider: event.provider, providerLabel: event.providerLabel, model: event.model }
        : null;
    case 'delta':
      return isText(event.text) ? { type: 'delta', text: event.text } : null;
    case 'done': {
      const usage = readUsage(event.usage);
      return usage ? { type: 'done', usage } : { type: 'done' };
    }
    case 'error':
      return { type: 'error', message: isText(event.message) ? event.message : 'unknown error' };
    default:
      return null;
  }
}

export interface ProviderChunk {
  text?: string;
  /** The model the provider says is answering. A router can pick one that differs from the one asked for. */
  model?: string;
  usage?: TokenUsage;
  /** Set when the provider reported a failure in the middle of a stream. */
  error?: string;
  finished: boolean;
}

/** Reads one chunk of an OpenAI-compatible chat completion stream. */
export function readProviderChunk(payload: string): ProviderChunk {
  if (payload === '[DONE]') return { finished: true };
  try {
    const value = JSON.parse(payload) as {
      model?: unknown;
      choices?: { delta?: { content?: unknown } }[];
      usage?: { prompt_tokens?: unknown; completion_tokens?: unknown } | null;
      error?: { message?: unknown } | string | null;
    };
    if (value.error) {
      const detail = typeof value.error === 'string' ? value.error : value.error.message;
      return { finished: true, error: typeof detail === 'string' ? detail : 'provider error' };
    }
    const chunk: ProviderChunk = { finished: false };
    if (typeof value.model === 'string' && value.model.length > 0) chunk.model = value.model;
    const content = value.choices?.[0]?.delta?.content;
    if (typeof content === 'string' && content.length > 0) chunk.text = content;
    const usage = value.usage;
    if (usage && typeof usage.prompt_tokens === 'number' && typeof usage.completion_tokens === 'number') {
      chunk.usage = { promptTokens: usage.prompt_tokens, completionTokens: usage.completion_tokens };
    }
    return chunk;
  } catch {
    // Providers occasionally send keep-alive comments or partial lines; skip them.
    return { finished: false };
  }
}
