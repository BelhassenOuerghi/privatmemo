import { cosine } from './scoring';
import type { Memory, MemoryCandidate, StoredEmbedding } from './types';

/**
 * `crypto.randomUUID` exists in browsers, Node and Workers. It is declared here
 * so this package compiles without pulling in the DOM or Node type libraries.
 */
declare const crypto: { randomUUID(): string };

export type EmbeddedCandidate = MemoryCandidate & { embedding?: StoredEmbedding };

export interface ReconcileContext {
  now: number;
  companionId: string;
  messageId?: string;
  /** Injected in tests; defaults to `crypto.randomUUID`. */
  newId?: () => string;
  /**
   * Cosine similarity at or above which two statements are treated as the same memory.
   * Required, because the right value depends on the embedder: pass its `calibration.duplicate`.
   */
  duplicateThreshold: number;
}

export interface ReconcileResult {
  /** The full memory list after applying the candidates. */
  memories: Memory[];
  added: Memory[];
  replaced: { old: Memory; by: Memory }[];
  reinforced: Memory[];
}

export function normalizeText(text: string): string {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, '')
    .replace(/\s+/g, ' ')
    .trim();
}

const expandContractions = (text: string) => text.replace(/n't\b/gi, ' not');

/** True for statements that deny something: "Is not vegetarian", "Has no siblings", "Doesn't eat meat". */
export function isNegated(text: string): boolean {
  return /\b(?:not|no|never|none|without|cannot)\b/i.test(expandContractions(text));
}

/** The statement with its negation removed, so "Is not vegetarian" and "Is vegetarian" can be recognised as opposites. */
function withoutNegation(text: string): string {
  return normalizeText(expandContractions(text))
    .replace(/\b(?:not|no|never)\b/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Merges new candidates into what is already known:
 *
 * - the same statement again reinforces the existing memory instead of duplicating it;
 * - a candidate replaces a known memory when it names it in `replaces`, states its
 *   exact opposite, or fills the same single-valued attribute with a different value
 *   (the old memory is kept, marked `replaced`, so the change stays auditable);
 * - anything else is added.
 *
 * Two candidates from one message never replace each other: someone who says
 * two things in one breath means both.
 *
 * Pure: the input list is not modified.
 */
export function reconcile(
  existing: readonly Memory[],
  candidates: readonly EmbeddedCandidate[],
  context: ReconcileContext,
): ReconcileResult {
  const { now, companionId, messageId, duplicateThreshold } = context;
  const newId = context.newId ?? (() => crypto.randomUUID());

  const memories = existing.map((memory) => ({ ...memory }));
  const added: Memory[] = [];
  const replaced: { old: Memory; by: Memory }[] = [];
  const reinforced: Memory[] = [];

  // An attribute that appears twice in one message is not acting as a single-valued slot.
  const attributeCounts = new Map<string, number>();
  for (const cand of candidates) {
    if (cand.attribute) attributeCounts.set(cand.attribute, (attributeCounts.get(cand.attribute) ?? 0) + 1);
  }

  for (const cand of candidates) {
    const normalized = normalizeText(cand.text);
    if (!normalized) continue;
    const negated = isNegated(cand.text);
    const active = memories.filter((memory) => memory.status === 'active');
    // Only memories that existed before this message can be replaced by it.
    const prior = active.filter((memory) => !added.includes(memory));

    let duplicate = active.find((memory) => normalizeText(memory.text) === normalized);
    let targets: Memory[] = [];
    if (!duplicate) {
      const core = withoutNegation(cand.text);
      const explicit = cand.replaces ? prior.filter((memory) => memory.id === cand.replaces) : [];
      const opposite = prior.filter(
        (memory) => isNegated(memory.text) !== negated && withoutNegation(memory.text) === core,
      );
      const slot = cand.attribute && attributeCounts.get(cand.attribute) === 1 ? cand.attribute : undefined;
      const sameSlot = slot ? prior.filter((memory) => memory.attribute === slot) : [];
      targets = explicit.length > 0 ? explicit : opposite.length > 0 ? opposite : sameSlot;
      if (targets.length === 0)
        duplicate = active.find((memory) => isNearDuplicate(memory, cand, duplicateThreshold));
    }

    if (duplicate) {
      duplicate.importance = Math.min(1, Math.max(duplicate.importance, cand.importance) + 0.05);
      duplicate.lastRecalledAt = now;
      if (!reinforced.includes(duplicate)) reinforced.push(duplicate);
      continue;
    }

    const memory: Memory = {
      id: newId(),
      text: cand.text,
      type: cand.type,
      importance: cand.importance,
      createdAt: now,
      recallCount: 0,
      status: 'active',
      companionId,
    };
    if (cand.attribute) memory.attribute = cand.attribute;
    if (messageId) memory.messageId = messageId;
    if (cand.embedding) memory.embedding = cand.embedding;

    for (const target of targets) {
      target.status = 'replaced';
      target.replacedBy = memory.id;
      replaced.push({ old: target, by: memory });
    }
    memories.push(memory);
    added.push(memory);
  }

  return { memories, added, replaced, reinforced };
}

/** Same embedder, nearly the same vector, and the same polarity: a statement and its denial share almost every word. */
function isNearDuplicate(memory: Memory, cand: EmbeddedCandidate, threshold: number): boolean {
  return (
    memory.embedding !== undefined &&
    cand.embedding !== undefined &&
    memory.embedding.model === cand.embedding.model &&
    isNegated(memory.text) === isNegated(cand.text) &&
    cosine(memory.embedding.vector, cand.embedding.vector) >= threshold
  );
}
