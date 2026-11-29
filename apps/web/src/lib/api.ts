import {
  type ChatMessage,
  decodeEvent,
  type KnownMemory,
  type MemoryCandidate,
  sseData,
  type TokenUsage,
} from '@privatmemo/core';

export type ChatOutcome =
  | {
      kind: 'reply';
      text: string;
      provider: string;
      providerLabel: string;
      model: string;
      usage?: TokenUsage;
      /** True when the reply was cut off: the model stopped early or the connection went quiet. */
      truncated: boolean;
    }
  | {
      kind: 'unavailable';
      /** `no_model`: none configured or all down. `quota`: daily budget used. `offline`: the API could not be reached. */
      reason: 'no_model' | 'quota' | 'offline';
      /** Whether the request left the browser. False only when the server could not be reached. */
      posted: boolean;
      resetsAt?: string;
    };

export interface ProviderInfo {
  name: string;
  label: string;
  state: 'ready' | 'no-model' | 'off';
  model?: string;
}

export interface Health {
  modelAvailable: boolean;
  providers: ProviderInfo[];
  quota: { perVisitorPerDay: number; totalPerDay: number; remaining: number; resetsAt: string };
}

export interface ApiClient {
  /** `signal` gives the request up from outside. A request given up before it was sent counts as not sent. */
  chat(
    messages: readonly ChatMessage[],
    onDelta?: (textSoFar: string) => void,
    signal?: AbortSignal,
  ): Promise<ChatOutcome>;
  /** Returns null when no model could do the extraction, so the caller can fall back to rules. */
  extract(
    message: string,
    known: readonly KnownMemory[],
    signal?: AbortSignal,
  ): Promise<MemoryCandidate[] | null>;
  health(): Promise<Health | null>;
}

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export interface ApiClientOptions {
  base?: string;
  /** Give up on a reply when nothing has arrived for this long. A stalled stream must not block the app. */
  idleTimeoutMs?: number;
  /**
   * Give up when the server has not started to answer a chat request after this long. The server
   * tries up to three providers and gives each about half a minute, so this is above that.
   */
  connectTimeoutMs?: number;
  /** Give up on a memory-extraction request after this long. Extraction then falls back to the rules. */
  extractTimeoutMs?: number;
}

const JSON_HEADERS = { 'content-type': 'application/json' };
const IDLE = Symbol('idle');

/** Resolves with the promise's value, or with `IDLE` if it takes longer than `ms`. */
function orIdle<T>(promise: Promise<T>, ms: number): Promise<T | typeof IDLE> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => resolve(IDLE), ms);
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

export function createApiClient(
  fetchImpl: FetchLike = (input, init) => fetch(input, init),
  options: ApiClientOptions = {},
): ApiClient {
  const {
    base = '',
    idleTimeoutMs = 30_000,
    connectTimeoutMs = 120_000,
    extractTimeoutMs = 75_000,
  } = options;

  return {
    async chat(messages, onDelta, signal) {
      if (signal?.aborted) return { kind: 'unavailable', reason: 'offline', posted: false };
      const controller = new AbortController();
      signal?.addEventListener('abort', () => controller.abort(), { once: true });
      const request = fetchImpl(`${base}/api/chat`, {
        method: 'POST',
        headers: JSON_HEADERS,
        body: JSON.stringify({ messages }),
        signal: controller.signal,
      });
      let response: Response;
      try {
        const answered = await orIdle(request, connectTimeoutMs);
        if (answered === IDLE) {
          // The request went out and nothing came back in time. It is given up, not left hanging.
          controller.abort();
          void request.catch(() => {});
          return { kind: 'unavailable', reason: 'offline', posted: true };
        }
        response = answered;
      } catch {
        return { kind: 'unavailable', reason: 'offline', posted: false };
      }

      if (response.status === 429) {
        const body = (await response.json().catch(() => ({}))) as { resetsAt?: string };
        return body.resetsAt
          ? { kind: 'unavailable', reason: 'quota', posted: true, resetsAt: body.resetsAt }
          : { kind: 'unavailable', reason: 'quota', posted: true };
      }
      if (!response.ok || !response.body) return { kind: 'unavailable', reason: 'no_model', posted: true };

      let text = '';
      let provider = 'unknown';
      let providerLabel = 'Unknown';
      let model = '';
      let usage: TokenUsage | undefined;
      let truncated = false;

      const events = sseData(response.body)[Symbol.asyncIterator]();
      try {
        for (;;) {
          const next = await orIdle(events.next(), idleTimeoutMs);
          if (next === IDLE) {
            // Nothing for too long: keep what arrived and stop waiting.
            truncated = true;
            controller.abort();
            void events.return(undefined).catch(() => {});
            break;
          }
          if (next.done) break;

          const event = decodeEvent(next.value);
          if (!event) continue;
          if (event.type === 'meta') {
            provider = event.provider;
            providerLabel = event.providerLabel;
            model = event.model;
          } else if (event.type === 'delta') {
            text += event.text;
            onDelta?.(text);
          } else if (event.type === 'done') {
            usage = event.usage;
          } else if (event.type === 'error') {
            truncated = true;
          }
        }
      } catch {
        truncated = true;
      }

      // A stream that broke before writing anything is as good as no model.
      if (text.trim() === '') return { kind: 'unavailable', reason: 'no_model', posted: true };
      const outcome: ChatOutcome = { kind: 'reply', text, provider, providerLabel, model, truncated };
      if (usage) outcome.usage = usage;
      return outcome;
    },

    async extract(message, known, signal) {
      if (signal?.aborted) return null;
      const controller = new AbortController();
      signal?.addEventListener('abort', () => controller.abort(), { once: true });
      const answer = (async (): Promise<MemoryCandidate[] | null> => {
        const response = await fetchImpl(`${base}/api/extract`, {
          method: 'POST',
          headers: JSON_HEADERS,
          body: JSON.stringify({ message, known }),
          signal: controller.signal,
        });
        if (!response.ok) return null;
        const body = (await response.json()) as { memories?: MemoryCandidate[] };
        return Array.isArray(body.memories) ? body.memories : null;
      })();
      try {
        const memories = await orIdle(answer, extractTimeoutMs);
        if (memories !== IDLE) return memories;
        controller.abort();
        void answer.catch(() => {});
        return null;
      } catch {
        return null;
      }
    },

    async health() {
      try {
        const response = await fetchImpl(`${base}/api/health`);
        if (!response.ok) return null;
        return (await response.json()) as Health;
      } catch {
        return null;
      }
    },
  };
}
