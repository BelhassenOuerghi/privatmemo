import { DurableObject } from 'cloudflare:workers';
import type { Env } from './env';

export interface QuotaResult {
  allowed: boolean;
  /** Requests this visitor has left today. */
  remaining: number;
  /** Why the request was refused: this visitor's own limit, or the limit shared by everyone. */
  reason?: 'visitor' | 'total';
}

const TWO_DAYS_MS = 2 * 86_400_000;

/**
 * Counts requests for one UTC day. There is one instance per day, so counters
 * reset by themselves at midnight, and an alarm deletes the instance's storage
 * two days later. It stores a salted hash per visitor and a number; no IP
 * address, no message content.
 *
 * A Durable Object is used because it is the one free Cloudflare primitive
 * that gives exact, race-free counters: requests to an instance run one at a time.
 */
export class Quota extends DurableObject<Env> {
  async take(visitor: string, perVisitor: number, total: number): Promise<QuotaResult> {
    const key = `v:${visitor}`;
    const [used = 0, all = 0] = await Promise.all([
      this.ctx.storage.get<number>(key),
      this.ctx.storage.get<number>('total'),
    ]);
    if (all >= total) return { allowed: false, remaining: 0, reason: 'total' };
    if (used >= perVisitor) return { allowed: false, remaining: 0, reason: 'visitor' };

    await this.ctx.storage.put({ [key]: used + 1, total: all + 1 });
    if ((await this.ctx.storage.getAlarm()) === null) {
      await this.ctx.storage.setAlarm(Date.now() + TWO_DAYS_MS);
    }
    return { allowed: true, remaining: Math.max(0, Math.min(perVisitor - used - 1, total - all - 1)) };
  }

  async peek(visitor: string, perVisitor: number, total: number): Promise<QuotaResult> {
    const [used = 0, all = 0] = await Promise.all([
      this.ctx.storage.get<number>(`v:${visitor}`),
      this.ctx.storage.get<number>('total'),
    ]);
    const remaining = Math.max(0, Math.min(perVisitor - used, total - all));
    if (all >= total) return { allowed: false, remaining: 0, reason: 'total' };
    if (used >= perVisitor) return { allowed: false, remaining: 0, reason: 'visitor' };
    return { allowed: true, remaining };
  }

  override async alarm(): Promise<void> {
    await this.ctx.storage.deleteAll();
  }
}
