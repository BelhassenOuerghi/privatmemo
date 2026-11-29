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

export function decodeEvent(payload: string): ChatEvent | null {
  try {
    const value = JSON.parse(payload) as ChatEvent;
    return typeof value === 'object' && value !== null && typeof value.type === 'string' ? value : null;
  } catch {
    return null;
  }
}

export interface ProviderChunk {
  text?: string;
  usage?: TokenUsage;
  finished: boolean;
}

/** Reads one chunk of an OpenAI-compatible chat completion stream. */
export function readProviderChunk(payload: string): ProviderChunk {
  if (payload === '[DONE]') return { finished: true };
  try {
    const value = JSON.parse(payload) as {
      choices?: { delta?: { content?: unknown } }[];
      usage?: { prompt_tokens?: unknown; completion_tokens?: unknown } | null;
    };
    const chunk: ProviderChunk = { finished: false };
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
