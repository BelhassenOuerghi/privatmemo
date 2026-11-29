/**
 * The portable export file. One JSON document holds everything the user has
 * built up, so they can leave with it, back it up or move it to another device.
 * The format is versioned; a reader must reject versions it does not know.
 */
import { z } from 'zod';
import { MEMORY_TYPES, type Memory, type Persona } from './types';

// zod can compile validators with `new Function`, which a strict Content-Security-Policy forbids.
// The app is served with one, so validation always uses the plain interpreter.
z.config({ jitless: true });

export const EXPORT_FORMAT = 'privatmemo-export';
export const EXPORT_VERSION = 1;

/** Length limits, shared by the schema that reads a file and the function that writes one. */
const LIMITS = {
  profileName: 80,
  personaName: 60,
  personaRole: 120,
  personaText: 600,
  memoryText: 500,
  messageText: 20_000,
} as const;

/** A time in milliseconds that a Date can hold: a whole number, not negative, not beyond the year 275760. */
const timestamp = z.number().int().nonnegative().max(8_640_000_000_000_000);

const memorySchema = z.object({
  id: z.string().min(1).max(100),
  text: z.string().min(1).max(LIMITS.memoryText),
  type: z.enum(MEMORY_TYPES),
  attribute: z.string().max(80).optional(),
  importance: z.number().min(0).max(1),
  createdAt: timestamp,
  lastRecalledAt: timestamp.optional(),
  recallCount: z.number().int().nonnegative(),
  status: z.enum(['active', 'replaced']),
  replacedBy: z.string().max(100).optional(),
  companionId: z.string().min(1).max(100),
  messageId: z.string().max(100).optional(),
});

const personaSchema = z.object({
  id: z.string().min(1).max(100),
  name: z.string().min(1).max(LIMITS.personaName),
  role: z.string().max(LIMITS.personaRole),
  style: z.string().max(LIMITS.personaText),
  greeting: z.string().max(LIMITS.personaText),
  starter: z.boolean(),
});

const messageSchema = z.object({
  id: z.string().min(1).max(100),
  companionId: z.string().min(1).max(100),
  role: z.enum(['user', 'assistant']),
  text: z.string().max(LIMITS.messageText),
  createdAt: timestamp,
});

export const exportSchema = z.object({
  format: z.literal(EXPORT_FORMAT),
  version: z.literal(EXPORT_VERSION),
  exportedAt: z.string(),
  profile: z.object({ name: z.string().max(LIMITS.profileName) }),
  companions: z.array(personaSchema).max(100),
  memories: z.array(memorySchema).max(50_000),
  messages: z.array(messageSchema).max(200_000),
});

export type ExportFile = z.infer<typeof exportSchema>;
export type ExportedMessage = z.infer<typeof messageSchema>;

export interface ExportInput {
  profileName: string;
  companions: readonly Persona[];
  memories: readonly Memory[];
  messages: readonly ExportedMessage[];
  now?: Date;
}

/**
 * Builds the export document. Embedding vectors are left out on purpose: they
 * are derived data, they are large, and they are tied to one model. The
 * importing device recomputes them.
 *
 * Text is cut to the limits `exportSchema` enforces, so a file written here is
 * always one `parseExport` accepts.
 */
export function createExport(input: ExportInput): ExportFile {
  return {
    format: EXPORT_FORMAT,
    version: EXPORT_VERSION,
    exportedAt: (input.now ?? new Date()).toISOString(),
    profile: { name: input.profileName.slice(0, LIMITS.profileName) },
    companions: input.companions.map((persona) => ({
      ...persona,
      name: persona.name.slice(0, LIMITS.personaName),
      role: persona.role.slice(0, LIMITS.personaRole),
      style: persona.style.slice(0, LIMITS.personaText),
      greeting: persona.greeting.slice(0, LIMITS.personaText),
    })),
    memories: input.memories.map(({ embedding: _embedding, ...rest }) => ({
      ...rest,
      text: rest.text.slice(0, LIMITS.memoryText),
    })),
    messages: input.messages.map(({ id, companionId, role, text, createdAt }) => ({
      id,
      companionId,
      role,
      text: text.slice(0, LIMITS.messageText),
      createdAt,
    })),
  };
}

export type ParseExportResult = { ok: true; data: ExportFile } | { ok: false; error: string };

/** Validates untrusted input (a file the user picked) before anything is stored. */
export function parseExport(input: unknown): ParseExportResult {
  let value = input;
  if (typeof input === 'string') {
    try {
      value = JSON.parse(input);
    } catch {
      return { ok: false, error: 'This file is not valid JSON.' };
    }
  }

  const header = z.object({ format: z.unknown(), version: z.unknown() }).safeParse(value);
  if (!header.success || header.data.format !== EXPORT_FORMAT) {
    return { ok: false, error: 'This is not a PrivatMemo export file.' };
  }
  if (header.data.version !== EXPORT_VERSION) {
    return {
      ok: false,
      error: `This export uses format version ${String(header.data.version)}, and this app reads version ${EXPORT_VERSION}.`,
    };
  }

  const result = exportSchema.safeParse(value);
  if (!result.success) {
    const issue = result.error.issues[0];
    const where = issue ? issue.path.join('.') : '';
    return { ok: false, error: `The export file is damaged${where ? ` (at ${where})` : ''}.` };
  }
  return { ok: true, data: result.data };
}
