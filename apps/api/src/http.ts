import { z } from 'zod';

const BASE_HEADERS = {
  'cache-control': 'no-store',
  'x-content-type-options': 'nosniff',
} as const;

export function json(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { ...BASE_HEADERS, 'content-type': 'application/json; charset=utf-8', ...headers },
  });
}

/** An empty answer, for a request that succeeded with nothing to say. */
export function noContent(): Response {
  return new Response(null, { status: 204, headers: BASE_HEADERS });
}

export const STREAM_HEADERS = {
  ...BASE_HEADERS,
  'content-type': 'text/event-stream; charset=utf-8',
} as const;

/**
 * The API is meant to be called by the PrivatMemo page that the same Worker
 * serves. Browsers send an `Origin` header on cross-site POSTs, so rejecting a
 * foreign origin stops other websites from spending this deployment's free
 * model budget through their visitors' browsers. Local development is allowed.
 */
export function isAllowedOrigin(origin: string | null, requestUrl: string): boolean {
  if (!origin) return true;
  try {
    const from = new URL(origin);
    if (from.hostname === 'localhost' || from.hostname === '127.0.0.1') return true;
    return from.host === new URL(requestUrl).host;
  } catch {
    return false;
  }
}

const MAX_MESSAGE_CHARS = 6_000;
const MAX_TOTAL_CHARS = 24_000;

export const chatRequestSchema = z
  .object({
    messages: z
      .array(
        z.object({
          role: z.enum(['system', 'user', 'assistant']),
          content: z.string().min(1).max(MAX_MESSAGE_CHARS),
        }),
      )
      .min(1)
      .max(40),
  })
  .refine((body) => body.messages.reduce((sum, m) => sum + m.content.length, 0) <= MAX_TOTAL_CHARS, {
    message: 'conversation too long',
  })
  .refine((body) => body.messages.at(-1)?.role === 'user', { message: 'last message must be from the user' });

export const extractRequestSchema = z.object({
  message: z.string().min(1).max(2_000),
  known: z
    .array(
      z.object({
        // Only what the extractor is shown. Anything else a client sends is dropped here.
        id: z.string().min(1).max(100),
        text: z.string().min(1).max(500),
      }),
    )
    .max(50)
    .default([]),
});

export type BodyResult = { ok: true; value: unknown } | { ok: false; status: 400 | 413 };

/**
 * Reads a JSON body of at most `maxBytes` bytes. The limit is enforced while
 * reading, so an oversized upload is refused without being buffered: first on
 * the declared length, then on the bytes actually received (which also covers
 * bodies sent without a length).
 */
export async function readJson(request: Request, maxBytes = 64_000): Promise<BodyResult> {
  const declared = request.headers.get('content-length');
  if (declared !== null && /^\d+$/.test(declared) && Number(declared) > maxBytes)
    return { ok: false, status: 413 };
  if (!request.body) return { ok: false, status: 400 };

  const reader = request.body.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    total += value.byteLength;
    if (total > maxBytes) {
      await reader.cancel().catch(() => {});
      return { ok: false, status: 413 };
    }
    chunks.push(value);
  }

  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  try {
    return { ok: true, value: JSON.parse(new TextDecoder().decode(bytes)) };
  } catch {
    return { ok: false, status: 400 };
  }
}

/**
 * Reads a limit from configuration. Only whole numbers are accepted; anything
 * else falls back to the default. Zero is a valid limit and means "allow nothing",
 * so spending can be paused by setting it.
 */
export function parseLimit(value: string | undefined, fallback: number): number {
  const text = value?.trim() ?? '';
  return /^\d+$/.test(text) ? Number.parseInt(text, 10) : fallback;
}

/**
 * The part of a network address that identifies one subscriber, used as the
 * quota key. An IPv4 address is used whole. An IPv6 address is cut to its /64
 * prefix, because one subscriber is normally given a whole /64 and could
 * otherwise claim a fresh allowance from each of its addresses. `ipv6Groups`
 * cuts it shorter: 3 groups is a /48, which is what one customer is often given.
 */
export function subscriberKey(address: string | null, ipv6Groups = 4): string {
  const ip = (address ?? '').trim().toLowerCase();
  if (ip === '') return 'local';
  const mapped = ip.match(/^::ffff:(\d+\.\d+\.\d+\.\d+)$/);
  if (mapped?.[1]) return mapped[1];
  if (!ip.includes(':')) return ip;

  const [head = '', tail = ''] = ip.split('::');
  const left = head === '' ? [] : head.split(':');
  const right = tail === '' ? [] : tail.split(':');
  const groups = ip.includes('::')
    ? [...left, ...new Array<string>(Math.max(0, 8 - left.length - right.length)).fill('0'), ...right]
    : left;
  return `${groups
    .slice(0, ipv6Groups)
    .map((group) => group.replace(/^0+(?=.)/, ''))
    .join(':')}::/${ipv6Groups * 16}`;
}

/** UTC calendar day, used as the quota window: "2026-11-29". */
export function utcDay(now: Date = new Date()): string {
  return now.toISOString().slice(0, 10);
}

/** ISO time of the next UTC midnight, when quotas reset. */
export function nextReset(now: Date = new Date()): string {
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1)).toISOString();
}
