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
  /** Cosine similarity above which two statements are treated as the same memory. */
  duplicateThreshold?: number;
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

/**
 * Merges new candidates into what is already known:
 *
 * - the same statement again reinforces the existing memory instead of duplicating it;
 * - a candidate that names a known memory in `replaces`, or fills the same
 *   single-valued attribute with a different value, replaces the old memory
 *   (the old one is kept, marked `replaced`, so the change stays auditable);
 * - anything else is added.
 *
 * Pure: the input list is not modified.
 */
export function reconcile(
  existing: readonly Memory[],
  candidates: readonly EmbeddedCandidate[],
  context: ReconcileContext,
): ReconcileResult {
  const { now, companionId, messageId, duplicateThreshold = 0.92 } = context;
  const newId = context.newId ?? (() => crypto.randomUUID());

  const memories = existing.map((memory) => ({ ...memory }));
  const added: Memory[] = [];
  const replaced: { old: Memory; by: Memory }[] = [];
  const reinforced: Memory[] = [];

  for (const cand of candidates) {
    const normalized = normalizeText(cand.text);
    if (!normalized) continue;
    const active = memories.filter((memory) => memory.status === 'active');

    const sameText = active.find((memory) => normalizeText(memory.text) === normalized);
    const explicit = cand.replaces ? active.find((memory) => memory.id === cand.replaces) : undefined;
    const sameSlot = cand.attribute
      ? active.find((memory) => memory.attribute === cand.attribute)
      : undefined;
    const target = explicit ?? sameSlot;

    const candidateEmbedding = cand.embedding;
    const nearDuplicate =
      !target && candidateEmbedding
        ? active.find(
            (memory) =>
              memory.embedding?.model === candidateEmbedding.model &&
              cosine(memory.embedding.vector, candidateEmbedding.vector) >= duplicateThreshold,
          )
        : undefined;

    const duplicate = sameText ?? nearDuplicate;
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

    if (target) {
      target.status = 'replaced';
      target.replacedBy = memory.id;
      replaced.push({ old: target, by: memory });
    }
    memories.push(memory);
    added.push(memory);
  }

  return { memories, added, replaced, reinforced };
}
