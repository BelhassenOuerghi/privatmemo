import {
  type ChatMessage,
  decodeEvent,
  type KnownMemory,
  type MemoryCandidate,
  sseData,
  type TokenUsage,
} from '@privatmemo/core';
import { memoryPass, type PassStore } from './pass';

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
      /**
       * `no_model`: none configured or all down. `quota`: the network's or everyone's daily budget is used.
       * `pass_used`: this browser's pass has no message left today. `no_pass`: this browser has no pass,
       * or the server no longer knows it. `offline`: the API could not be reached.
       */
      reason: 'no_model' | 'quota' | 'pass_used' | 'no_pass' | 'offline';
      /** Whether the request left the browser. False when the server could not be reached or there is no pass. */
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
  /** Messages a pass allows per day and, when this browser has a pass, what it has left today. */
  access?: { messagesPerDay: number; pass?: { valid: boolean; remaining: number } };
}

/** What the access form asks. */
export interface AccessAnswers {
  email: string;
  heardFrom: string;
  wantsToTest: string;
}

export type AccessResult =
  | { ok: true; messagesPerDay: number }
  /** `invalid`: the server refused an answer. `limit`: too many forms today. `offline`: no answer. */
  | { ok: false; reason: 'invalid' | 'limit' | 'offline' };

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
  /** Sends the access form. On success this browser keeps the pass it gets back. */
  requestAccess(answers: AccessAnswers): Promise<AccessResult>;
  /**
   * Deletes this browser's answers to the access form on the server, and forgets the pass.
   * `none` when there was nothing to delete; `offline` when the server could not be asked, and the pass is kept.
   */
  deleteAccess(): Promise<'deleted' | 'none' | 'offline'>;
  /** Whether this browser holds a pass, and a way to hear when that changes. */
  hasPass(): boolean;
  onPassChange(listener: () => void): () => void;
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
  /** Where the access pass is kept. Without one, nothing is ever sent to a model. */
  pass?: PassStore;
}

const JSON_HEADERS = { 'content-type': 'application/json' };
const IDLE = Symbol('idle');
const PASS = /^[A-Za-z0-9_-]{43}$/;

const bearer = (pass: string) => ({ authorization: `Bearer ${pass}` });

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
    pass: passes = memoryPass(),
  } = options;

  /** Forgets a pass the server no longer knows, unless another tab has put a new one in its place. */
  const forget = (pass: string) => {
    if (passes.get() === pass) passes.clear();
  };

  return {
    async chat(messages, onDelta, signal) {
      if (signal?.aborted) return { kind: 'unavailable', reason: 'offline', posted: false };
      const pass = passes.get();
      // Without a pass nothing goes to the server: the reply is scripted on this device.
      if (!pass) return { kind: 'unavailable', reason: 'no_pass', posted: false };
      const controller = new AbortController();
      signal?.addEventListener('abort', () => controller.abort(), { once: true });
      const request = fetchImpl(`${base}/api/chat`, {
        method: 'POST',
        headers: { ...JSON_HEADERS, ...bearer(pass) },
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

      if (response.status === 401) {
        forget(pass);
        return { kind: 'unavailable', reason: 'no_pass', posted: true };
      }
      if (response.status === 429) {
        const body = (await response.json().catch(() => ({}))) as { resetsAt?: string; reason?: string };
        const reason = body.reason === 'pass' ? 'pass_used' : 'quota';
        return body.resetsAt
          ? { kind: 'unavailable', reason, posted: true, resetsAt: body.resetsAt }
          : { kind: 'unavailable', reason, posted: true };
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
      const pass = passes.get();
      if (!pass) return null;
      const controller = new AbortController();
      signal?.addEventListener('abort', () => controller.abort(), { once: true });
      const answer = (async (): Promise<MemoryCandidate[] | null> => {
        const response = await fetchImpl(`${base}/api/extract`, {
          method: 'POST',
          headers: { ...JSON_HEADERS, ...bearer(pass) },
          body: JSON.stringify({ message, known }),
          signal: controller.signal,
        });
        if (response.status === 401) forget(pass);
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
      const pass = passes.get();
      try {
        const response = await fetchImpl(`${base}/api/health`, pass ? { headers: bearer(pass) } : undefined);
        if (!response.ok) return null;
        const health = (await response.json()) as Health;
        // The server no longer knows the pass (its answers were deleted): the access form is shown again.
        if (pass && health.access?.pass?.valid === false) forget(pass);
        return health;
      } catch {
        return null;
      }
    },

    async requestAccess(answers) {
      try {
        const response = await fetchImpl(`${base}/api/access`, {
          method: 'POST',
          headers: JSON_HEADERS,
          body: JSON.stringify(answers),
        });
        if (response.status === 400 || response.status === 413) return { ok: false, reason: 'invalid' };
        if (response.status === 429) return { ok: false, reason: 'limit' };
        if (!response.ok) return { ok: false, reason: 'offline' };
        const body = (await response.json()) as { pass?: unknown; messagesPerDay?: unknown };
        if (typeof body.pass !== 'string' || !PASS.test(body.pass)) return { ok: false, reason: 'offline' };
        passes.set(body.pass);
        return {
          ok: true,
          messagesPerDay: typeof body.messagesPerDay === 'number' ? body.messagesPerDay : 0,
        };
      } catch {
        return { ok: false, reason: 'offline' };
      }
    },

    async deleteAccess() {
      const pass = passes.get();
      if (!pass) return 'none';
      try {
        const response = await fetchImpl(`${base}/api/access`, { method: 'DELETE', headers: bearer(pass) });
        if (response.status === 204) {
          forget(pass);
          return 'deleted';
        }
        if (response.status === 404 || response.status === 401) {
          forget(pass);
          return 'none';
        }
        return 'offline';
      } catch {
        return 'offline';
      }
    },

    hasPass: () => passes.get() !== null,
    onPassChange: (listener) => passes.subscribe(listener),
  };
}
