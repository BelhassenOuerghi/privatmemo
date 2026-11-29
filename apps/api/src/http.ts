import { MEMORY_TYPES } from '@privatmemo/core';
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
        id: z.string().min(1).max(100),
        text: z.string().min(1).max(500),
        type: z.enum(MEMORY_TYPES),
        attribute: z.string().max(80).optional(),
      }),
    )
    .max(50)
    .default([]),
});

export async function readJson(request: Request, maxBytes = 64_000): Promise<unknown | undefined> {
  const text = await request.text();
  if (text.length > maxBytes) return undefined;
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

export function parseLimit(value: string | undefined, fallback: number): number {
  const parsed = Number.parseInt(value ?? '', 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

/** UTC calendar day, used as the quota window: "2026-11-29". */
export function utcDay(now: Date = new Date()): string {
  return now.toISOString().slice(0, 10);
}

/** ISO time of the next UTC midnight, when quotas reset. */
export function nextReset(now: Date = new Date()): string {
  return new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate() + 1)).toISOString();
}
