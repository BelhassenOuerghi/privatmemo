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
      /** True when the model stopped before finishing. */
      truncated: boolean;
    }
  | {
      kind: 'unavailable';
      /** `no_model`: none configured or all down. `quota`: daily budget used. `offline`: the API could not be reached. */
      reason: 'no_model' | 'quota' | 'offline';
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
  chat(messages: readonly ChatMessage[], onDelta?: (textSoFar: string) => void): Promise<ChatOutcome>;
  /** Returns null when no model could do the extraction, so the caller can fall back to rules. */
  extract(message: string, known: readonly KnownMemory[]): Promise<MemoryCandidate[] | null>;
  health(): Promise<Health | null>;
}

type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

const JSON_HEADERS = { 'content-type': 'application/json' };

export function createApiClient(
  fetchImpl: FetchLike = (input, init) => fetch(input, init),
  base = '',
): ApiClient {
  return {
    async chat(messages, onDelta) {
      let response: Response;
      try {
        response = await fetchImpl(`${base}/api/chat`, {
          method: 'POST',
          headers: JSON_HEADERS,
          body: JSON.stringify({ messages }),
        });
      } catch {
        return { kind: 'unavailable', reason: 'offline' };
      }

      if (response.status === 429) {
        const body = (await response.json().catch(() => ({}))) as { resetsAt?: string };
        return body.resetsAt
          ? { kind: 'unavailable', reason: 'quota', resetsAt: body.resetsAt }
          : { kind: 'unavailable', reason: 'quota' };
      }
      if (!response.ok || !response.body) return { kind: 'unavailable', reason: 'no_model' };

      let text = '';
      let provider = 'unknown';
      let providerLabel = 'Unknown';
      let model = '';
      let usage: TokenUsage | undefined;
      let truncated = false;

      try {
        for await (const payload of sseData(response.body)) {
          const event = decodeEvent(payload);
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
      if (text.trim() === '') return { kind: 'unavailable', reason: 'no_model' };
      const outcome: ChatOutcome = { kind: 'reply', text, provider, providerLabel, model, truncated };
      if (usage) outcome.usage = usage;
      return outcome;
    },

    async extract(message, known) {
      try {
        const response = await fetchImpl(`${base}/api/extract`, {
          method: 'POST',
          headers: JSON_HEADERS,
          body: JSON.stringify({ message, known }),
        });
        if (!response.ok) return null;
        const body = (await response.json()) as { memories?: MemoryCandidate[] };
        return Array.isArray(body.memories) ? body.memories : null;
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
