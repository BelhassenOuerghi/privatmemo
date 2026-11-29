import { z } from 'zod';
import { clamp01 } from './scoring';
import { type ChatMessage, MEMORY_TYPES, type Memory, type MemoryCandidate } from './types';

const MAX_CANDIDATES = 4;

export type KnownMemory = Pick<Memory, 'id' | 'text' | 'type' | 'attribute'>;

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
  importance: z.coerce.number().catch(0.5),
  attribute: z.string().trim().min(1).max(60).optional().catch(undefined),
  replaces: z.string().trim().min(1).optional().catch(undefined),
});

/**
 * Parses a model's answer into candidates. Models wrap JSON in prose or code
 * fences often enough that this looks for the outermost object instead of
 * trusting the whole string, and drops any item that does not validate
 * instead of failing the lot.
 */
export function parseExtraction(raw: string, knownIds: ReadonlySet<string>): MemoryCandidate[] {
  const start = raw.indexOf('{');
  const end = raw.lastIndexOf('}');
  if (start === -1 || end <= start) return [];

  let parsed: unknown;
  try {
    parsed = JSON.parse(raw.slice(start, end + 1));
  } catch {
    return [];
  }

  const items = (parsed as { memories?: unknown }).memories;
  if (!Array.isArray(items)) return [];

  const out: MemoryCandidate[] = [];
  for (const item of items) {
    const result = candidateSchema.safeParse(item);
    if (!result.success) continue;
    const { text, type, importance, attribute, replaces } = result.data;
    const cand: MemoryCandidate = { text, type, importance: clamp01(importance) };
    if (attribute) cand.attribute = attribute.toLowerCase();
    // Only accept ids the model was actually shown; anything else is a hallucinated reference.
    if (replaces && knownIds.has(replaces)) cand.replaces = replaces;
    out.push(cand);
    if (out.length === MAX_CANDIDATES) break;
  }
  return out;
}
