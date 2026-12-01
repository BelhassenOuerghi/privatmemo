import { DurableObject } from 'cloudflare:workers';
import type { Env } from './env';

export interface QuotaResult {
  allowed: boolean;
  /** What this visitor has left today: requests, or access forms. */
  remaining: number;
  /** Why the request was refused: this visitor's own limit, or the limit shared by everyone. */
  reason?: 'visitor' | 'total';
}

/** What is counted: requests to a model, or access forms. Each has its own counters and limits. */
export type Counted = 'request' | 'form';

const KEYS: Record<Counted, { prefix: string; total: string }> = {
  request: { prefix: 'v:', total: 'total' },
  form: { prefix: 'f:', total: 'forms' },
};

const TWO_DAYS_MS = 2 * 86_400_000;

const hex = (bytes: Uint8Array) => Array.from(bytes, (byte) => byte.toString(16).padStart(2, '0')).join('');

/**
 * Counts requests for one UTC day. There is one instance per day, so counters
 * reset by themselves at midnight, and an alarm deletes the instance's storage
 * two days after the first thing was stored in it.
 *
 * What is stored is a number per visitor and per kind of thing counted, keyed
 * by a hash of the visitor's address. The hash is salted with a random value that is created here on
 * first use, never leaves this object, and is deleted with the counters. So
 * the stored keys cannot be recomputed from an address by anyone, cannot be
 * linked from one day to the next, and no address or message is ever stored.
 *
 * A Durable Object is used because it is the one free Cloudflare primitive
 * that gives exact, race-free counters: requests to an instance run one at a time.
 */
export class Quota extends DurableObject<Env> {
  private salt: string | undefined;

  private async visitorKey(address: string, counted: Counted = 'request'): Promise<string> {
    if (!this.salt) {
      let salt = await this.ctx.storage.get<string>('salt');
      if (!salt) {
        salt = hex(crypto.getRandomValues(new Uint8Array(16)));
        await this.ctx.storage.put({ salt });
      }
      // The clean-up is scheduled as soon as anything is stored, so an object that only ever answered
      // "how much is left?" is deleted too. It is checked every time the object wakes up, so a salt
      // without an alarm cannot last, and an alarm that is set is never moved.
      if ((await this.ctx.storage.getAlarm()) === null) {
        await this.ctx.storage.setAlarm(Date.now() + TWO_DAYS_MS);
      }
      // Remembered only once the alarm is in place: if scheduling failed, the next call tries again.
      this.salt = salt;
    }
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(`${this.salt}|${address}`));
    return `${KEYS[counted].prefix}${hex(new Uint8Array(digest).slice(0, 12))}`;
  }

  private async counts(key: string, totalKey = KEYS.request.total): Promise<[used: number, all: number]> {
    const [used = 0, all = 0] = await Promise.all([
      this.ctx.storage.get<number>(key),
      this.ctx.storage.get<number>(totalKey),
    ]);
    return [used, all];
  }

  /** Counts one request, or one access form, if both limits allow it. */
  async take(
    address: string,
    perVisitor: number,
    total: number,
    counted: Counted = 'request',
  ): Promise<QuotaResult> {
    const key = await this.visitorKey(address, counted);
    const totalKey = KEYS[counted].total;
    const [used, all] = await this.counts(key, totalKey);
    if (all >= total) return { allowed: false, remaining: 0, reason: 'total' };
    if (used >= perVisitor) return { allowed: false, remaining: 0, reason: 'visitor' };

    await this.ctx.storage.put({ [key]: used + 1, [totalKey]: all + 1 });
    return { allowed: true, remaining: Math.max(0, Math.min(perVisitor - used - 1, total - all - 1)) };
  }

  /** Reports what is left without counting anything. */
  async peek(address: string, perVisitor: number, total: number): Promise<QuotaResult> {
    const [used, all] = await this.counts(await this.visitorKey(address));
    if (all >= total) return { allowed: false, remaining: 0, reason: 'total' };
    if (used >= perVisitor) return { allowed: false, remaining: 0, reason: 'visitor' };
    return { allowed: true, remaining: Math.max(0, Math.min(perVisitor - used, total - all)) };
  }

  /** Gives back one request that was counted but could not be served, because every provider failed. */
  async refund(address: string, counted: Counted = 'request'): Promise<void> {
    const key = await this.visitorKey(address, counted);
    const totalKey = KEYS[counted].total;
    const [used, all] = await this.counts(key, totalKey);
    if (used > 0) await this.ctx.storage.put({ [key]: used - 1, [totalKey]: Math.max(0, all - 1) });
  }

  override async alarm(): Promise<void> {
    await this.ctx.storage.deleteAll();
    this.salt = undefined;
  }
}
