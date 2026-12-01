/**
 * What the Worker tests share: the Worker with fake storage behind it, and stand-ins for a provider's
 * stream. The quota counter runs on a Map; the database runs on Node's own SQLite, with the real schema.
 */
import { type ChatEvent, decodeEvent } from '@privatmemo/core';
import { vi } from 'vitest';
import { newPass, passHash } from '../src/access';
import type { Env } from '../src/env';
import { utcDay } from '../src/http';
import worker from '../src/index';
import { Quota } from '../src/quota';
import { fakeD1 } from './stubs/d1';

export const ORIGIN = 'https://privatmemo.example';

/** The parts of Durable Object storage that `Quota` uses, backed by a Map. */
export function fakeStorage() {
  const map = new Map<string, unknown>();
  let alarm: number | null = null;
  return {
    map,
    alarmTime: () => alarm,
    async get(key: string) {
      return map.get(key);
    },
    async put(entries: Record<string, unknown>) {
      for (const [key, value] of Object.entries(entries)) map.set(key, value);
    },
    async getAlarm() {
      return alarm;
    },
    async setAlarm(time: number) {
      alarm = time;
    },
    async deleteAll() {
      map.clear();
      alarm = null;
    },
  };
}

export function setup(vars: Partial<Env> = {}) {
  const storage = fakeStorage();
  const quota = new Quota({ storage } as never, {} as never);
  const assets = vi.fn(async () => new Response('<html>app</html>'));
  const days: string[] = [];
  const d1 = fakeD1();
  const env = {
    ASSETS: { fetch: assets },
    DB: d1.db,
    QUOTA: {
      idFromName: (name: string) => {
        days.push(name);
        return name;
      },
      get: () => quota,
    },
    ...vars,
  } as unknown as Env;
  /**
   * Requests to a model need a pass. Unless a test sends its own, or says `pass: false`, it gets this
   * one: known to the database, and already used for ten of its twenty replies today, so that a test
   * of extraction need not send a reply first. Tests of passes themselves (access.test.ts) send their own.
   */
  let seeded: Promise<string> | undefined;
  const knownPass = () => {
    seeded ??= (async () => {
      const pass = newPass();
      d1.sqlite
        .prepare(
          `INSERT INTO access (pass_hash, email, heard_from, wants_to_test, created_at, day, replies)
           VALUES (?1, 'test@example.org', 'tests', 'tests', ?2, ?3, 10)`,
        )
        .run(await passHash(pass), new Date().toISOString(), utcDay());
      return pass;
    })();
    return seeded;
  };
  const call = async (path: string, init: RequestInit & { ip?: string; pass?: false } = {}) => {
    const headers = new Headers(init.headers);
    if (init.ip) headers.set('cf-connecting-ip', init.ip);
    const toModel = path === '/api/chat' || path === '/api/extract';
    if (toModel && init.pass !== false && !headers.has('authorization'))
      headers.set('authorization', `Bearer ${await knownPass()}`);
    return worker.fetch(new Request(`${ORIGIN}${path}`, { ...init, headers }) as never, env);
  };
  const post = (path: string, body: unknown, extra: RequestInit & { ip?: string; pass?: false } = {}) =>
    call(path, { method: 'POST', body: JSON.stringify(body), ...extra });
  return { env, storage, quota, assets, days, call, post, sqlite: d1.sqlite };
}

export const GROQ = { GROQ_API_KEY: 'gk', GROQ_MODEL: 'groq-model' };
export const CHAT = { messages: [{ role: 'user', content: 'Hello' }] };

export function upstream(lines: string[]): Response {
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const line of lines) controller.enqueue(encoder.encode(`data: ${line}\n\n`));
        controller.close();
      },
    }),
    { status: 200 },
  );
}

export const delta = (text: string) => JSON.stringify({ choices: [{ delta: { content: text } }] });

export async function events(response: Response): Promise<ChatEvent[]> {
  const text = await response.text();
  return text
    .split('\n\n')
    .filter((block) => block.startsWith('data: '))
    .map((block) => decodeEvent(block.slice(6)))
    .filter((event): event is ChatEvent => event !== null);
}
