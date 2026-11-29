import { z } from 'zod';
import { clamp01 } from './scoring';
import { type ChatMessage, MEMORY_TYPES, type Memory, type MemoryCandidate } from './types';

const MAX_CANDIDATES = 4;
/** Model output longer than this is cut before parsing, so parsing work is bounded. */
const MAX_OUTPUT_CHARS = 20_000;
/** How many opening braces to try as the start of the JSON object. */
const MAX_PARSE_ATTEMPTS = 40;

/** The only attributes that act as single-valued slots. Anything else a model invents is ignored. */
const SLOT_ATTRIBUTES = new Set(['name', 'age', 'location', 'occupation', 'employer']);

/** A stored memory as the extractor sees it: its id, so a new statement can say what it replaces, and its text. Nothing else is sent. */
export type KnownMemory = Pick<Memory, 'id' | 'text'>;

/** Builds the request that asks a language model to extract memories from one user message. */
export function buildExtractionMessages(message: string, known: readonly KnownMemory[]): ChatMessage[] {
  const knownList =
    known.length === 0 ? '(none yet)' : known.map((memory) => `[${memory.id}] ${memory.text}`).join('\n');

  const system = [
    'You maintain a memory of durable facts about a user.',
    "From the user's latest message, extract only what is worth remembering in future conversations: stable facts, preferences, goals and dated events.",
    'Ignore small talk, questions, and statements about other people that say nothing about the user.',
    '',
    'Return JSON only, in this shape:',
    '{"memories":[{"text":"...","type":"fact|preference|event|goal","importance":0.0,"attribute":"...","replaces":"..."}]}',
    '',
    'Rules:',
    '- "text": one short statement without "I" or "the user", for example "Works as a data analyst".',
    '- Write "text" in English, whatever language the message is in.',
    '- "importance": a number from 0 to 1.',
    '- "attribute": only for things a person has one of (name, age, location, occupation, employer). Otherwise leave it out.',
    '- "replaces": the id of a known memory that this message contradicts or updates. Otherwise leave it out.',
    `- At most ${MAX_CANDIDATES} memories. If nothing is worth remembering, return {"memories":[]}.`,
    '',
    'Known memories:',
    knownList,
  ].join('\n');

  return [
    { role: 'system', content: system },
    { role: 'user', content: message },
  ];
}

const candidateSchema = z.object({
  text: z.string().trim().min(3).max(200),
  type: z.enum(MEMORY_TYPES),
  importance: z.unknown().optional(),
  attribute: z.unknown().optional(),
  replaces: z.unknown().optional(),
});

/** A usable number from 0 to 1, or 0.5 when the model sent null, text or nothing. */
function toImportance(value: unknown): number {
  const parsed =
    typeof value === 'number'
      ? value
      : typeof value === 'string' && value.trim() !== ''
        ? Number(value)
        : Number.NaN;
  return Number.isFinite(parsed) ? clamp01(parsed) : 0.5;
}

/** Index of the brace that closes the object opened at `start`, or -1. Braces inside strings are ignored. */
function closingBrace(text: string, start: number): number {
  let depth = 0;
  let inString = false;
  for (let i = start; i < text.length; i++) {
    const char = text.charAt(i);
    if (inString) {
      if (char === '\\') i++;
      else if (char === '"') inString = false;
    } else if (char === '"') inString = true;
    else if (char === '{') depth++;
    else if (char === '}' && --depth === 0) return i;
  }
  return -1;
}

/**
 * Finds the first JSON object in the text that has a `memories` array.
 * Models often wrap JSON in prose or code fences, and the prose may contain
 * braces of its own, so each opening brace is tried in turn.
 */
function findMemories(raw: string): unknown[] | null {
  const text = raw.slice(0, MAX_OUTPUT_CHARS);
  let attempts = 0;
  for (
    let start = text.indexOf('{');
    start !== -1 && attempts < MAX_PARSE_ATTEMPTS;
    start = text.indexOf('{', start + 1)
  ) {
    attempts++;
    const end = closingBrace(text, start);
    if (end === -1) continue;
    try {
      const value = JSON.parse(text.slice(start, end + 1)) as { memories?: unknown } | null;
      if (value && Array.isArray(value.memories)) return value.memories;
    } catch {
      // Not JSON from this brace; try the next one.
    }
  }
  return null;
}

/**
 * Parses a model's answer into candidates. Anything that does not validate is
 * dropped item by item instead of failing the lot, and references to memories
 * or attributes the model was not offered are ignored.
 */
export function parseExtraction(raw: string, knownIds: ReadonlySet<string>): MemoryCandidate[] {
  const items = findMemories(raw);
  if (!items) return [];

  const out: MemoryCandidate[] = [];
  for (const item of items) {
    const result = candidateSchema.safeParse(item);
    if (!result.success) continue;
    const { text, type, importance, attribute, replaces } = result.data;
    const cand: MemoryCandidate = { text, type, importance: toImportance(importance) };

    const slot = typeof attribute === 'string' ? attribute.trim().toLowerCase() : '';
    if (SLOT_ATTRIBUTES.has(slot)) cand.attribute = slot;
    // Only accept ids the model was actually shown; anything else is a hallucinated reference.
    if (typeof replaces === 'string' && knownIds.has(replaces.trim())) cand.replaces = replaces.trim();

    out.push(cand);
    if (out.length === MAX_CANDIDATES) break;
  }
  return out;
}
