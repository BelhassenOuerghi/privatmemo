/**
 * The loop behind every message: recall, reply, learn.
 *
 * 1. Recall: embed the message and rank what is already known.
 * 2. Reply: send the persona, the recalled memories and recent turns to the
 *    model. If no model can be reached, write a scripted reply instead.
 * 3. Learn: extract memories from the message and reconcile them with what is
 *    known (add, reinforce or replace).
 *
 * Every step is recorded in an `Inspection` stored with the reply, which is
 * what the Memory Inspector shows.
 */
import {
  buildPrompt,
  cosine,
  demoReply,
  type Embedder,
  estimateTokens,
  extractCandidates,
  type KnownMemory,
  type Memory,
  type MemoryCandidate,
  markRecalled,
  type Persona,
  reconcile,
  retrieve,
  salience,
} from '@privatmemo/core';
import type { AppStore, Inspection, SavedMemory, StoredMessage, Trace } from '../storage/store';
import type { ApiClient, ChatOutcome } from './api';

export interface ChatDeps {
  store: AppStore;
  api: ApiClient;
  embedder: Embedder;
  now: () => number;
  newId: () => string;
}

export interface SendInput {
  text: string;
  companion: Persona;
  userName: string;
  /** Earlier messages with this companion, oldest first. */
  history: readonly StoredMessage[];
  /** Every memory, including replaced ones. */
  memories: readonly Memory[];
  /** Called with the reply text so far while the model is writing. */
  onDelta?: (textSoFar: string) => void;
}

export interface SendResult {
  userMessage: StoredMessage;
  reply: StoredMessage;
  /** The full memory list after this turn. */
  memories: Memory[];
  /** Set when the model could not be used, so the UI can explain why. */
  unavailable?: Extract<ChatOutcome, { kind: 'unavailable' }>;
}

const MAX_KNOWN_FOR_EXTRACTION = 30;

/** Gives every active memory a vector from the current embedder, re-embedding ones made by another. */
export async function ensureEmbedded(
  embedder: Embedder,
  memories: readonly Memory[],
): Promise<{ memories: Memory[]; changed: Memory[] }> {
  const stale = memories.filter((m) => m.status === 'active' && m.embedding?.model !== embedder.id);
  if (stale.length === 0) return { memories: [...memories], changed: [] };

  const vectors = await embedder.embed(stale.map((m) => m.text));
  const updated = new Map<string, Memory>();
  stale.forEach((memory, index) => {
    const vector = vectors[index];
    if (vector) updated.set(memory.id, { ...memory, embedding: { model: embedder.id, vector } });
  });
  return {
    memories: memories.map((memory) => updated.get(memory.id) ?? memory),
    changed: [...updated.values()],
  };
}

function closestKnown(queryVector: readonly number[], memories: readonly Memory[]): KnownMemory[] {
  return memories
    .filter((memory) => memory.status === 'active')
    .map((memory) => ({
      memory,
      similarity: memory.embedding ? cosine(queryVector, memory.embedding.vector) : 0,
    }))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, MAX_KNOWN_FOR_EXTRACTION)
    .map(({ memory }) => {
      const known: KnownMemory = { id: memory.id, text: memory.text, type: memory.type };
      if (memory.attribute) known.attribute = memory.attribute;
      return known;
    });
}

export async function sendMessage(deps: ChatDeps, input: SendInput): Promise<SendResult> {
  const { store, api, embedder } = deps;
  const startedAt = deps.now();
  const text = input.text.trim();

  const userMessage: StoredMessage = {
    id: deps.newId(),
    companionId: input.companion.id,
    role: 'user',
    text,
    createdAt: startedAt,
  };
  await store.saveMessage(userMessage);

  // 1. Recall.
  const embedded = await ensureEmbedded(embedder, input.memories);
  const [queryVector = []] = await embedder.embed([text]);
  const ranked = retrieve(queryVector, embedded.memories, { now: startedAt, model: embedder.id });

  // 2. Reply.
  const prompt = buildPrompt({
    persona: input.companion,
    userName: input.userName,
    memories: ranked.map((item) => item.memory),
    history: input.history.map((message) => ({ role: message.role, content: message.text })),
    userMessage: text,
  });
  const outcome = await api.chat(prompt.messages, input.onDelta);
  const modelReplied = outcome.kind === 'reply';

  // 3. Learn.
  let candidates: MemoryCandidate[] = [];
  let extraction: Inspection['extraction'] = 'skipped';
  if (salience(text).worthRemembering) {
    const viaModel = modelReplied
      ? await api.extract(text, closestKnown(queryVector, embedded.memories))
      : null;
    if (viaModel) {
      candidates = viaModel;
      extraction = 'model';
    } else {
      candidates = extractCandidates(text);
      extraction = 'rules';
    }
  }
  const candidateVectors = candidates.length > 0 ? await embedder.embed(candidates.map((c) => c.text)) : [];
  const learned = reconcile(
    embedded.memories,
    candidates.map((cand, index) => {
      const vector = candidateVectors[index];
      return vector ? { ...cand, embedding: { model: embedder.id, vector } } : cand;
    }),
    { now: startedAt, companionId: input.companion.id, messageId: userMessage.id, newId: deps.newId },
  );

  // Recalled memories get their statistics updated, unless this turn replaced them.
  const recalled = new Map(
    markRecalled(
      ranked.map((item) => item.memory),
      startedAt,
    ).map((memory) => [memory.id, memory]),
  );
  const memories = learned.memories.map((memory) => {
    const bumped = recalled.get(memory.id);
    return bumped && memory.status === 'active'
      ? { ...memory, recallCount: bumped.recallCount, lastRecalledAt: startedAt }
      : memory;
  });

  const replacedByNewId = new Map(learned.replaced.map(({ old, by }) => [by.id, old]));
  const saved: SavedMemory[] = [
    ...learned.added.map((memory): SavedMemory => {
      const old = replacedByNewId.get(memory.id);
      return old
        ? {
            memoryId: memory.id,
            text: memory.text,
            type: memory.type,
            change: 'replaced',
            replacedText: old.text,
          }
        : { memoryId: memory.id, text: memory.text, type: memory.type, change: 'new' };
    }),
    ...learned.reinforced.map(
      (memory): SavedMemory => ({
        memoryId: memory.id,
        text: memory.text,
        type: memory.type,
        change: 'reinforced',
      }),
    ),
  ];

  const finishedAt = deps.now();
  let replyText: string;
  let trace: Trace;
  if (outcome.kind === 'reply') {
    replyText = outcome.text;
    trace = {
      provider: outcome.provider,
      providerLabel: outcome.providerLabel,
      model: outcome.model,
      latencyMs: finishedAt - startedAt,
      promptTokens: outcome.usage?.promptTokens ?? prompt.breakdown.totalTokens,
      completionTokens: outcome.usage?.completionTokens ?? estimateTokens(outcome.text),
      tokensEstimated: !outcome.usage,
    };
  } else {
    replyText = demoReply({
      userName: input.userName,
      saved: learned.added.map((memory) => memory.text),
      used: ranked.map((item) => item.memory.text),
    });
    trace = {
      provider: 'scripted',
      providerLabel: 'Scripted reply (no model)',
      latencyMs: finishedAt - startedAt,
      promptTokens: 0,
      completionTokens: 0,
      tokensEstimated: false,
    };
  }

  const reply: StoredMessage = {
    id: deps.newId(),
    companionId: input.companion.id,
    role: 'assistant',
    text: replyText,
    createdAt: finishedAt,
    inspection: {
      used: ranked.map((item) => ({
        memoryId: item.memory.id,
        text: item.memory.text,
        type: item.memory.type,
        relevance: item.relevance,
        recency: item.recency,
        importance: item.importance,
        score: item.score,
      })),
      saved,
      sent: modelReplied ? prompt.breakdown : null,
      trace,
      extraction,
      embedder: embedder.id,
    },
  };

  // Persist only what changed: re-embedded, recalled, added, replaced or reinforced memories.
  const changedIds = new Set<string>([
    ...embedded.changed.map((memory) => memory.id),
    ...ranked.map((item) => item.memory.id),
    ...learned.added.map((memory) => memory.id),
    ...learned.replaced.map(({ old }) => old.id),
    ...learned.reinforced.map((memory) => memory.id),
  ]);
  await store.saveMemories(memories.filter((memory) => changedIds.has(memory.id)));
  await store.saveMessage(reply);

  const result: SendResult = { userMessage, reply, memories };
  if (outcome.kind === 'unavailable') result.unavailable = outcome;
  return result;
}
