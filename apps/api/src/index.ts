/**
 * PrivatMemo edge API.
 *
 * The Worker never stores a message or a memory. It forwards a prompt that the
 * browser assembled to a free model provider (with fallback), asks a model to
 * extract memories from one message, and enforces daily limits. The one thing
 * it keeps about a visitor is what they wrote in the access form, with their
 * pass's count for the day (see `access.ts`).
 */
import { buildExtractionMessages, encodeEvent, parseExtraction } from '@privatmemo/core';
import {
  accessRequestSchema,
  accessStore,
  DEFAULT_MESSAGES_PER_PASS,
  newPass,
  passFrom,
  passHash,
  retentionCutoff,
} from './access';
import type { Env } from './env';
import {
  chatRequestSchema,
  extractRequestSchema,
  isAllowedOrigin,
  json,
  nextReset,
  noContent,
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

/**
 * Access forms per network per UTC day, and for everyone together, so a script cannot fill the table.
 * For forms an IPv6 network is a /48, which one customer is often given whole, not a /64.
 */
const DEFAULT_FORMS_PER_NETWORK = 5;
const FORMS_TOTAL = 500;

function limits(env: Env) {
  return {
    perVisitor: parseLimit(env.DAILY_LIMIT_PER_VISITOR, DEFAULT_PER_VISITOR),
    total: parseLimit(env.DAILY_LIMIT_TOTAL, DEFAULT_TOTAL),
    perPass: parseLimit(env.DAILY_MESSAGES_PER_PASS, DEFAULT_MESSAGES_PER_PASS),
    formsPerNetwork: parseLimit(env.DAILY_FORMS_PER_NETWORK, DEFAULT_FORMS_PER_NETWORK),
  };
}

/** The day's counter object, and the key this visitor is counted under. */
function counter(request: Request, env: Env) {
  const stub = env.QUOTA.get(env.QUOTA.idFromName(`day:${utcDay()}`));
  // The address is handed to the counter object, which hashes it with a salt of its own. It is not stored or logged.
  const ip = request.headers.get('cf-connecting-ip');
  const address = subscriberKey(ip);
  const network = subscriberKey(ip, 3);
  const { perVisitor, total, formsPerNetwork } = limits(env);
  return {
    take: (): Promise<QuotaResult> => stub.take(address, perVisitor, total),
    peek: (): Promise<QuotaResult> => stub.peek(address, perVisitor, total),
    refund: (): Promise<void> => stub.refund(address),
    takeForm: (): Promise<QuotaResult> => stub.take(network, formsPerNetwork, FORMS_TOTAL, 'form'),
  };
}

function quotaRefused(result: QuotaResult): Response {
  return json({ error: 'quota', reason: result.reason ?? 'visitor', resetsAt: nextReset() }, 429);
}

/** The request carries something that is not a pass, or a pass that is not (or no longer) known. */
function passRefused(): Response {
  return json({ error: 'pass' }, 401, { 'www-authenticate': 'Bearer error="invalid_token"' });
}

/** Gives back what a pass was charged, logging instead of failing if that is not possible. */
async function settle(giveBack: () => Promise<void>): Promise<void> {
  await giveBack().catch((error: unknown) =>
    console.error('pass refund failed', error instanceof Error ? error.message : 'unknown'),
  );
}

/** The pass has no message left today. */
function passUsed(): Response {
  return json({ error: 'quota', reason: 'pass', resetsAt: nextReset() }, 429);
}

type PassOf = { kind: 'none' } | { kind: 'refused' } | { kind: 'pass'; hash: string };

/** The pass a request carries, as the hash it is stored under. */
async function passOf(request: Request): Promise<PassOf> {
  const pass = passFrom(request);
  if (pass === 'none') return { kind: 'none' };
  if (pass === 'malformed') return { kind: 'refused' };
  return { kind: 'pass', hash: await passHash(pass) };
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
  const { perVisitor, total, perPass } = limits(env);
  const state = await counter(request, env).peek();
  const pass = await passOf(request);
  const left =
    pass.kind === 'pass' ? await accessStore(env.DB).remaining(pass.hash, utcDay(), perPass) : null;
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
    access: {
      messagesPerDay: perPass,
      // Only when the request carries a pass: whether it is known, and what it has left today.
      ...(pass.kind !== 'none' && { pass: { valid: left !== null, remaining: left ?? 0 } }),
    },
  });
}

async function chat(request: Request, env: Env): Promise<Response> {
  const body = await readJson(request);
  if (!body.ok) return json({ error: body.status === 413 ? 'too_large' : 'bad_request' }, body.status);
  const parsed = chatRequestSchema.safeParse(body.value);
  if (!parsed.success) return json({ error: 'bad_request' }, 400);

  const conversation = parsed.data.messages;
  const providers = configuredProviders(env);
  if (providers.length === 0) return json({ error: 'no_model' }, 503);

  // A pass is counted first: it is the visitor's own limit. Whatever is counted is given back below
  // when a later step refuses the request or nothing is served.
  const pass = await passOf(request);
  if (pass.kind === 'refused') return passRefused();
  const store = accessStore(env.DB);
  const day = utcDay();
  let passRemaining: number | undefined;
  if (pass.kind === 'pass') {
    const taken = await store.takeReply(pass.hash, day, limits(env).perPass);
    if (!taken.ok) return taken.reason === 'unknown' ? passRefused() : passUsed();
    passRemaining = taken.remaining;
  }
  const giveBack = async () => {
    if (pass.kind === 'pass') await store.refundReply(pass.hash, day);
  };
  // Until a reply is on its way, whatever happens (a limit, no provider, a failure of the counter
  // itself) gives the pass its message back.
  let served = false;
  try {
    const quota = counter(request, env);
    const allowance = await quota.take();
    if (!allowance.allowed) return quotaRefused(allowance);

    const { stream, failures } = await openChatStream(providers, conversation, {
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
    served = true;

    const encoder = new TextEncoder();
    const events = new ReadableStream<Uint8Array>({
      async start(controller) {
        const send = (event: Parameters<typeof encodeEvent>[0]) =>
          controller.enqueue(encoder.encode(encodeEvent(event)));
        send({
          type: 'meta',
          provider: stream.provider.name,
          providerLabel: stream.provider.label,
          model: stream.model,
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
      headers: {
        ...STREAM_HEADERS,
        'x-quota-remaining': String(allowance.remaining),
        ...(passRemaining !== undefined && { 'x-pass-remaining': String(passRemaining) }),
      },
    });
  } finally {
    if (!served) await settle(giveBack);
  }
}

async function extract(request: Request, env: Env): Promise<Response> {
  const body = await readJson(request);
  if (!body.ok) return json({ error: body.status === 413 ? 'too_large' : 'bad_request' }, body.status);
  const parsed = extractRequestSchema.safeParse(body.value);
  if (!parsed.success) return json({ error: 'bad_request' }, 400);

  const { message, known } = parsed.data;
  const providers = configuredProviders(env);
  if (providers.length === 0) return json({ error: 'no_model' }, 503);

  const pass = await passOf(request);
  if (pass.kind === 'refused') return passRefused();
  const store = accessStore(env.DB);
  const day = utcDay();
  if (pass.kind === 'pass') {
    const taken = await store.takeExtraction(pass.hash, day);
    if (taken === 'unknown') return passRefused();
    // Not a used-up day: there is no reply served today that is still waiting for its extraction.
    if (taken === 'none') return json({ error: 'no_reply' }, 409);
  }
  const giveBack = async () => {
    if (pass.kind === 'pass') await store.refundExtraction(pass.hash, day);
  };
  let served = false;
  try {
    const quota = counter(request, env);
    const allowance = await quota.take();
    if (!allowance.allowed) return quotaRefused(allowance);

    const messages = buildExtractionMessages(message, known);
    const { result, failures } = await completeOnce(providers, messages, { maxTokens: 300, temperature: 0 });
    logFailures('extract', failures);
    if (!result) {
      await quota.refund();
      return json({ error: 'providers_unavailable' }, 503);
    }
    served = true;

    const memories = parseExtraction(result.text, new Set(known.map((memory) => memory.id)));
    return json({ memories, provider: result.provider.name }, 200, {
      'x-quota-remaining': String(allowance.remaining),
    });
  } finally {
    if (!served) await settle(giveBack);
  }
}

/** The access form: stores the answers and hands out a new pass. */
async function requestAccess(request: Request, env: Env): Promise<Response> {
  const body = await readJson(request, 4_000);
  if (!body.ok) return json({ error: body.status === 413 ? 'too_large' : 'bad_request' }, body.status);
  const parsed = accessRequestSchema.safeParse(body.value);
  if (!parsed.success) return json({ error: 'bad_request' }, 400);

  const forms = await counter(request, env).takeForm();
  if (!forms.allowed) return quotaRefused(forms);

  const pass = newPass();
  await accessStore(env.DB).add(await passHash(pass), parsed.data);
  return json({ pass, messagesPerDay: limits(env).perPass }, 201);
}

/** Deletes the answers of the pass the request carries. The pass stops working with them. */
async function deleteAccess(request: Request, env: Env): Promise<Response> {
  const pass = await passOf(request);
  if (pass.kind !== 'pass') return passRefused();
  return (await accessStore(env.DB).remove(pass.hash)) ? noContent() : json({ error: 'not_found' }, 404);
}

type Handler = (request: Request, env: Env) => Promise<Response>;

const ROUTES: Record<string, Partial<Record<'GET' | 'POST' | 'DELETE', Handler>>> = {
  '/api/health': { GET: health },
  '/api/chat': { POST: chat },
  '/api/extract': { POST: extract },
  '/api/access': { POST: requestAccess, DELETE: deleteAccess },
};

export default {
  async fetch(request, env): Promise<Response> {
    const url = new URL(request.url);
    if (!url.pathname.startsWith('/api/')) return env.ASSETS.fetch(request);

    const route = ROUTES[url.pathname];
    if (!route) return json({ error: 'not_found' }, 404);
    const handle = route[request.method as keyof typeof route];
    if (!handle) return json({ error: 'method_not_allowed' }, 405, { allow: Object.keys(route).join(', ') });
    if (!isAllowedOrigin(request.headers.get('origin'), request.url))
      return json({ error: 'forbidden' }, 403);

    try {
      return await handle(request, env);
    } catch (error) {
      // Log the failure, never the request body.
      console.error('api error', url.pathname, error instanceof Error ? error.message : 'unknown');
      return json({ error: 'internal' }, 500);
    }
  },

  /** Daily: deletes the answers to the access form once they are older than the retention period. */
  async scheduled(_controller, env, ctx): Promise<void> {
    ctx.waitUntil(
      accessStore(env.DB)
        .removeOlderThan(retentionCutoff())
        .then((count) => console.log(`access retention removed=${count}`)),
    );
  },
} satisfies ExportedHandler<Env>;
