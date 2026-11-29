/**
 * PrivatMemo edge API.
 *
 * The Worker is stateless with respect to users: it never stores a message, a
 * memory or an account. It does three things: forwards a prompt that the
 * browser assembled to a free model provider (with fallback), asks a model to
 * extract memories from one message, and enforces a daily request quota.
 */
import { buildExtractionMessages, encodeEvent, parseExtraction } from '@privatmemo/core';
import type { Env } from './env';
import {
  chatRequestSchema,
  extractRequestSchema,
  isAllowedOrigin,
  json,
  nextReset,
  parseLimit,
  readJson,
  STREAM_HEADERS,
  utcDay,
} from './http';
import { completeOnce, configuredProviders, openChatStream, providerStatus } from './providers';
import type { QuotaResult } from './quota';

export { Quota } from './quota';

const DEFAULT_PER_VISITOR = 60;
const DEFAULT_TOTAL = 3000;

function limits(env: Env) {
  return {
    perVisitor: parseLimit(env.DAILY_LIMIT_PER_VISITOR, DEFAULT_PER_VISITOR),
    total: parseLimit(env.DAILY_LIMIT_TOTAL, DEFAULT_TOTAL),
  };
}

/** A per-day, salted hash of the visitor's address. The address itself is never stored or logged. */
async function visitorId(request: Request, env: Env, day: string): Promise<string> {
  const ip = request.headers.get('cf-connecting-ip') ?? 'local';
  const data = new TextEncoder().encode(`${day}|${env.QUOTA_SALT ?? 'privatmemo'}|${ip}`);
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
  return Array.from(digest.slice(0, 12), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

async function quota(request: Request, env: Env, mode: 'take' | 'peek'): Promise<QuotaResult> {
  const day = utcDay();
  const { perVisitor, total } = limits(env);
  const stub = env.QUOTA.get(env.QUOTA.idFromName(`day:${day}`));
  const visitor = await visitorId(request, env, day);
  return mode === 'take' ? stub.take(visitor, perVisitor, total) : stub.peek(visitor, perVisitor, total);
}

function quotaRefused(result: QuotaResult): Response {
  return json({ error: 'quota', reason: result.reason ?? 'visitor', resetsAt: nextReset() }, 429);
}

async function health(request: Request, env: Env): Promise<Response> {
  const status = providerStatus(env);
  const { perVisitor, total } = limits(env);
  const state = await quota(request, env, 'peek');
  return json({
    ok: true,
    /** When no provider is ready, the browser writes scripted replies itself. */
    modelAvailable: status.some((provider) => provider.state === 'ready'),
    providers: status,
    quota: {
      perVisitorPerDay: perVisitor,
      totalPerDay: total,
      remaining: state.remaining,
      resetsAt: nextReset(),
    },
  });
}

async function chat(request: Request, env: Env): Promise<Response> {
  const parsed = chatRequestSchema.safeParse(await readJson(request));
  if (!parsed.success) return json({ error: 'bad_request' }, 400);

  const providers = configuredProviders(env);
  if (providers.length === 0) return json({ error: 'no_model' }, 503);

  const allowance = await quota(request, env, 'take');
  if (!allowance.allowed) return quotaRefused(allowance);

  const { stream, failures } = await openChatStream(providers, parsed.data.messages, {
    maxTokens: 400,
    temperature: 0.7,
  });
  if (!stream) {
    return json(
      {
        error: 'providers_unavailable',
        tried: failures.map((f) => ({ provider: f.provider, status: f.status })),
      },
      503,
    );
  }

  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: Parameters<typeof encodeEvent>[0]) =>
        controller.enqueue(encoder.encode(encodeEvent(event)));
      send({
        type: 'meta',
        provider: stream.provider.name,
        providerLabel: stream.provider.label,
        model: stream.provider.model,
      });
      try {
        for await (const text of stream.deltas) send({ type: 'delta', text });
        const usage = stream.usage();
        send(usage ? { type: 'done', usage } : { type: 'done' });
      } catch {
        send({ type: 'error', message: 'The model stopped answering before it finished.' });
      } finally {
        controller.close();
      }
    },
  });

  return new Response(body, {
    headers: { ...STREAM_HEADERS, 'x-quota-remaining': String(allowance.remaining) },
  });
}

async function extract(request: Request, env: Env): Promise<Response> {
  const parsed = extractRequestSchema.safeParse(await readJson(request));
  if (!parsed.success) return json({ error: 'bad_request' }, 400);

  const providers = configuredProviders(env);
  if (providers.length === 0) return json({ error: 'no_model' }, 503);

  const allowance = await quota(request, env, 'take');
  if (!allowance.allowed) return quotaRefused(allowance);

  const { message, known } = parsed.data;
  const messages = buildExtractionMessages(
    message,
    known.map(({ id, text, type, attribute }) =>
      attribute ? { id, text, type, attribute } : { id, text, type },
    ),
  );
  const result = await completeOnce(providers, messages, { maxTokens: 300, temperature: 0 });
  if (!result) return json({ error: 'providers_unavailable' }, 503);

  const memories = parseExtraction(result.text, new Set(known.map((memory) => memory.id)));
  return json({ memories, provider: result.provider.name }, 200, {
    'x-quota-remaining': String(allowance.remaining),
  });
}

export default {
  async fetch(request, env): Promise<Response> {
    const url = new URL(request.url);
    if (!url.pathname.startsWith('/api/')) return env.ASSETS.fetch(request);

    if (!isAllowedOrigin(request.headers.get('origin'), request.url))
      return json({ error: 'forbidden' }, 403);

    try {
      if (url.pathname === '/api/health' && request.method === 'GET') return await health(request, env);
      if (url.pathname === '/api/chat' && request.method === 'POST') return await chat(request, env);
      if (url.pathname === '/api/extract' && request.method === 'POST') return await extract(request, env);
      return json({ error: 'not_found' }, 404);
    } catch (error) {
      // Log the failure, never the request body.
      console.error('api error', url.pathname, error instanceof Error ? error.message : 'unknown');
      return json({ error: 'internal' }, 500);
    }
  },
} satisfies ExportedHandler<Env>;
