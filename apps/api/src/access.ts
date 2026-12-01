/**
 * Access passes: what a visitor gets for filling the access form.
 *
 * The form asks for an email address, how the visitor heard of PrivatMemo and what they want to test.
 * It is not an account: the address is not checked and nobody is contacted at it. In return the browser
 * gets a pass, a random token that allows a number of model messages per UTC day. A message is one
 * reply and the memory extraction that follows it.
 *
 * Only a SHA-256 hash of the pass is stored, next to the answers, so a copy of the table cannot be used
 * to send messages. Rows are deleted by the first daily run after RETENTION_DAYS, or when the visitor
 * deletes them.
 */
import { z } from 'zod';
import { utcDay } from './http';

/** Messages a pass allows per UTC day, unless `DAILY_MESSAGES_PER_PASS` says otherwise. */
export const DEFAULT_MESSAGES_PER_PASS = 20;

/** How long the answers are kept after the form. */
export const RETENTION_DAYS = 365;

const DAY_MS = 86_400_000;

// Something that looks like an address: a local part, an @, and a domain with at least one dot.
// It is not verified, so a stricter pattern would only turn away unusual real addresses.
const EMAIL = /^[^\s@]+@[^\s@.]+(?:\.[^\s@.]+)+$/;

// Control characters (line breaks, terminal escape sequences) and the marks that reorder text have no
// place in a one-line answer. Stored, they would reach whoever reads the answers: raw in a terminal, or
// rearranged on a page.
const CONTROL = /[\p{Cc}\u200E\u200F\u202A-\u202E\u2066-\u2069]/u;
const noControl = (text: string) => !CONTROL.test(text);

const answer = z.string().normalize('NFC').trim().min(2).max(200).refine(noControl);

export const accessRequestSchema = z.object({
  email: z.string().normalize('NFC').trim().toLowerCase().max(254).regex(EMAIL).refine(noControl),
  heardFrom: answer,
  wantsToTest: answer,
});

export type AccessAnswers = z.infer<typeof accessRequestSchema>;

const PASS = /^[A-Za-z0-9_-]{43}$/;

/** A new pass: 32 random bytes, base64url without padding (43 characters). */
export function newPass(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(32));
  return btoa(String.fromCharCode(...bytes))
    .replaceAll('+', '-')
    .replaceAll('/', '_')
    .replace(/=+$/, '');
}

/** The SHA-256 hash under which a pass is stored, in hex. */
export async function passHash(pass: string): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(pass));
  return Array.from(new Uint8Array(digest), (byte) => byte.toString(16).padStart(2, '0')).join('');
}

/**
 * The pass a request carries in `Authorization: Bearer <pass>`. `none` when the header is absent,
 * `malformed` when it is there but holds no pass.
 */
export function passFrom(request: Request): string | 'none' | 'malformed' {
  const header = request.headers.get('authorization');
  if (header === null) return 'none';
  // The scheme is case-insensitive (RFC 7235).
  const match = header.match(/^Bearer\s+(\S+)$/i);
  return match?.[1] && PASS.test(match[1]) ? match[1] : 'malformed';
}

/** The ISO time before which rows are deleted. */
export function retentionCutoff(now: Date = new Date()): string {
  return new Date(now.getTime() - RETENTION_DAYS * DAY_MS).toISOString();
}

export type Taken = { ok: true; remaining: number } | { ok: false; reason: 'unknown' | 'used' };

/** The queries on the `access` table. Each count is changed by a single statement, so it cannot race. */
export function accessStore(db: D1Database) {
  const exists = async (hash: string) =>
    (await db.prepare('SELECT 1 AS found FROM access WHERE pass_hash = ?1').bind(hash).first()) !== null;

  return {
    async add(hash: string, answers: AccessAnswers, now: Date = new Date()): Promise<void> {
      await db
        .prepare(
          `INSERT INTO access (pass_hash, email, heard_from, wants_to_test, created_at, day)
           VALUES (?1, ?2, ?3, ?4, ?5, ?6)`,
        )
        .bind(hash, answers.email, answers.heardFrom, answers.wantsToTest, now.toISOString(), utcDay(now))
        .run();
    },

    /**
     * Counts one reply if the pass has one left on `day`. The counts of an earlier day are dropped first.
     * All the assignments read the row as it was before the update, so `day` changes last in effect.
     * A request still carrying yesterday's date after the row has moved on to today is refused: it must
     * not move the row back a day and reset today's count. ISO days compare correctly as text.
     */
    async takeReply(hash: string, day: string, perDay: number): Promise<Taken> {
      const row = await db
        .prepare(
          `UPDATE access SET
             replies = CASE WHEN day = ?2 THEN replies + 1 ELSE 1 END,
             extractions = CASE WHEN day = ?2 THEN extractions ELSE 0 END,
             day = ?2
           WHERE pass_hash = ?1 AND ?3 > 0 AND day <= ?2 AND (day < ?2 OR replies < ?3)
           RETURNING replies`,
        )
        .bind(hash, day, perDay)
        .first<{ replies: number }>();
      if (row) return { ok: true, remaining: Math.max(0, perDay - row.replies) };
      return { ok: false, reason: (await exists(hash)) ? 'used' : 'unknown' };
    },

    /** Gives back a reply that was counted but not served. */
    async refundReply(hash: string, day: string): Promise<void> {
      await db
        .prepare(
          `UPDATE access SET replies = replies - 1, extractions = MIN(extractions, replies - 1)
           WHERE pass_hash = ?1 AND day = ?2 AND replies > 0`,
        )
        .bind(hash, day)
        .run();
    },

    /**
     * Counts one memory extraction if a reply served on `day` has not had one yet. The app asks for an
     * extraction only after a reply, so this does not limit it; it stops a pass being used for
     * extractions alone. A reply just before midnight UTC loses its extraction, which then falls back
     * to the rules in the browser.
     */
    async takeExtraction(hash: string, day: string): Promise<'ok' | 'none' | 'unknown'> {
      const row = await db
        .prepare(
          `UPDATE access SET extractions = extractions + 1
           WHERE pass_hash = ?1 AND day = ?2 AND extractions < replies
           RETURNING extractions`,
        )
        .bind(hash, day)
        .first<{ extractions: number }>();
      if (row) return 'ok';
      return (await exists(hash)) ? 'none' : 'unknown';
    },

    /** Gives back an extraction that was counted but not served. */
    async refundExtraction(hash: string, day: string): Promise<void> {
      await db
        .prepare(
          'UPDATE access SET extractions = extractions - 1 WHERE pass_hash = ?1 AND day = ?2 AND extractions > 0',
        )
        .bind(hash, day)
        .run();
    },

    /** Replies left on `day`, or null when the pass is not known. */
    async remaining(hash: string, day: string, perDay: number): Promise<number | null> {
      const row = await db
        .prepare('SELECT day, replies FROM access WHERE pass_hash = ?1')
        .bind(hash)
        .first<{ day: string; replies: number }>();
      if (!row) return null;
      return row.day === day ? Math.max(0, perDay - row.replies) : perDay;
    },

    /** Deletes the row of a pass. Returns whether there was one. */
    async remove(hash: string): Promise<boolean> {
      const result = await db.prepare('DELETE FROM access WHERE pass_hash = ?1').bind(hash).run();
      return result.meta.changes > 0;
    },

    /** Deletes every row whose form is older than `cutoff`. Returns how many there were. */
    async removeOlderThan(cutoff: string): Promise<number> {
      const result = await db.prepare('DELETE FROM access WHERE created_at < ?1').bind(cutoff).run();
      return result.meta.changes;
    },
  };
}
