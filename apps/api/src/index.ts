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
  subscriberKey,
  utcDay,
} from './http';
import {
  completeOnce,
  configuredProviders,
  openChatStream,
  type ProviderError,
  providerStatus,
} from './providers';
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

/** The day's counter object, and the key this visitor is counted under. */
function counter(request: Request, env: Env) {
  const stub = env.QUOTA.get(env.QUOTA.idFromName(`day:${utcDay()}`));
  // The address is handed to the counter object, which hashes it with a salt of its own. It is not stored or logged.
  const address = subscriberKey(request.headers.get('cf-connecting-ip'));
  const { perVisitor, total } = limits(env);
  return {
    take: (): Promise<QuotaResult> => stub.take(address, perVisitor, total),
    peek: (): Promise<QuotaResult> => stub.peek(address, perVisitor, total),
    refund: (): Promise<void> => stub.refund(address),
  };
}

function quotaRefused(result: QuotaResult): Response {
  return json({ error: 'quota', reason: result.reason ?? 'visitor', resetsAt: nextReset() }, 429);
}

/** Records which provider failed and how. Name and status only: never the provider's message, which can echo the prompt. */
function logFailures(route: string, failures: readonly ProviderError[]): void {
  for (const failure of failures) {
    console.warn(
      `provider failed route=${route} provider=${failure.provider} status=${failure.status} reason=${failure.reason}`,
    );
  }
}

async function health(request: Request, env: Env): Promise<Response> {
  const status = providerStatus(env);
  const { perVisitor, total } = limits(env);
  const state = await counter(request, env).peek();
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
  const body = await readJson(request);
  if (!body.ok) return json({ error: body.status === 413 ? 'too_large' : 'bad_request' }, body.status);
  const parsed = chatRequestSchema.safeParse(body.value);
  if (!parsed.success) return json({ error: 'bad_request' }, 400);

  const providers = configuredProviders(env);
  if (providers.length === 0) return json({ error: 'no_model' }, 503);

  const quota = counter(request, env);
  const allowance = await quota.take();
  if (!allowance.allowed) return quotaRefused(allowance);

  const { stream, failures } = await openChatStream(providers, parsed.data.messages, {
    maxTokens: 400,
    temperature: 0.7,
  });
  logFailures('chat', failures);
  if (!stream) {
    // Nothing was served, so the request does not count against the visitor.
    await quota.refund();
    return json(
      {
        error: 'providers_unavailable',
        tried: failures.map((f) => ({ provider: f.provider, status: f.status })),
      },
      503,
    );
  }

  const encoder = new TextEncoder();
  const events = new ReadableStream<Uint8Array>({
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
      } catch (error) {
        if (error && typeof error === 'object' && 'provider' in error)
          logFailures('chat', [error as ProviderError]);
        send({ type: 'error', message: 'The model stopped answering before it finished.' });
      } finally {
        controller.close();
      }
    },
  });

  return new Response(events, {
    headers: { ...STREAM_HEADERS, 'x-quota-remaining': String(allowance.remaining) },
  });
}

async function extract(request: Request, env: Env): Promise<Response> {
  const body = await readJson(request);
  if (!body.ok) return json({ error: body.status === 413 ? 'too_large' : 'bad_request' }, body.status);
  const parsed = extractRequestSchema.safeParse(body.value);
  if (!parsed.success) return json({ error: 'bad_request' }, 400);

  const providers = configuredProviders(env);
  if (providers.length === 0) return json({ error: 'no_model' }, 503);

  const quota = counter(request, env);
  const allowance = await quota.take();
  if (!allowance.allowed) return quotaRefused(allowance);

  const { message, known } = parsed.data;
  const messages = buildExtractionMessages(
    message,
    known.map(({ id, text, type, attribute }) =>
      attribute ? { id, text, type, attribute } : { id, text, type },
    ),
  );
  const { result, failures } = await completeOnce(providers, messages, { maxTokens: 300, temperature: 0 });
  logFailures('extract', failures);
  if (!result) {
    await quota.refund();
    return json({ error: 'providers_unavailable' }, 503);
  }

  const memories = parseExtraction(result.text, new Set(known.map((memory) => memory.id)));
  return json({ memories, provider: result.provider.name }, 200, {
    'x-quota-remaining': String(allowance.remaining),
  });
}

const ROUTES: Record<
  string,
  { method: 'GET' | 'POST'; handle: (request: Request, env: Env) => Promise<Response> }
> = {
  '/api/health': { method: 'GET', handle: health },
  '/api/chat': { method: 'POST', handle: chat },
  '/api/extract': { method: 'POST', handle: extract },
};

export default {
  async fetch(request, env): Promise<Response> {
    const url = new URL(request.url);
    if (!url.pathname.startsWith('/api/')) return env.ASSETS.fetch(request);

    const route = ROUTES[url.pathname];
    if (!route) return json({ error: 'not_found' }, 404);
    if (request.method !== route.method)
      return json({ error: 'method_not_allowed' }, 405, { allow: route.method });
    if (!isAllowedOrigin(request.headers.get('origin'), request.url))
      return json({ error: 'forbidden' }, 403);

    try {
      return await route.handle(request, env);
    } catch (error) {
      // Log the failure, never the request body.
      console.error('api error', url.pathname, error instanceof Error ? error.message : 'unknown');
      return json({ error: 'internal' }, 500);
    }
  },
} satisfies ExportedHandler<Env>;
