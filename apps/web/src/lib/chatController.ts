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
 * what the Memory Inspector shows. Anything that leaves the browser is
 * recorded there: the prompt for the reply, and the extraction request.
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
  /** Used for the rest of a turn if `embedder` fails. Without it, such a turn fails. */
  fallbackEmbedder?: Embedder;
  /** The time in milliseconds. Used for how long a reply took and for how recent a memory is. */
  now: () => number;
  /**
   * The `createdAt` of the next stored message. Messages are ordered by it, so it must never
   * return the same value twice, and it must be later than every message already stored. That
   * can mean running ahead of the clock, which is why it is separate from `now`. Without it,
   * messages are stamped with `now`, which must then never return the same value twice.
   */
  stamp?: () => number;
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
  /** The memories this turn added or changed: re-embedded, recalled, added, replaced or reinforced. */
  changedMemories: Memory[];
  /** The full memory list after this turn, as computed from the list that was passed in. */
  memories: Memory[];
  /** Set when the model could not be used, so the UI can explain why. */
  unavailable?: Extract<ChatOutcome, { kind: 'unavailable' }>;
}

const MAX_KNOWN_FOR_EXTRACTION = 8;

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

/**
 * The known memories that go to the extractor with the message, so it can say
 * "this replaces that". Only memories related to the message are sent: an
 * unrelated memory cannot be contradicted by it, and has no reason to leave
 * the browser. How similar counts as related depends on the embedder.
 */
export function relatedKnown(
  queryVector: readonly number[],
  memories: readonly Memory[],
  /** The embedder that made `queryVector`: its id, and how similar it counts as related. */
  embedder: Pick<Embedder, 'id' | 'calibration'>,
): KnownMemory[] {
  return (
    memories
      // Vectors from another embedder are not comparable with the query, whatever their length.
      .filter((memory) => memory.status === 'active' && memory.embedding?.model === embedder.id)
      .map((memory) => ({ memory, similarity: cosine(queryVector, memory.embedding?.vector ?? []) }))
      .filter(({ similarity }) => similarity >= embedder.calibration.related)
      .sort((a, b) => b.similarity - a.similarity)
      .slice(0, MAX_KNOWN_FOR_EXTRACTION)
      .map(({ memory }) => ({ id: memory.id, text: memory.text }))
  );
}

export async function sendMessage(deps: ChatDeps, input: SendInput): Promise<SendResult> {
  const { store, api } = deps;
  const startedAt = deps.now();
  // Without a separate stamp, a message is stamped with the clock reading already taken for it.
  const stampOr = (reading: number) => (deps.stamp ? deps.stamp() : reading);
  const text = input.text.trim();
  const companionId = input.companion.id;

  const userMessage: StoredMessage = {
    id: deps.newId(),
    companionId,
    role: 'user',
    text,
    createdAt: stampOr(startedAt),
  };
  await store.saveMessage(userMessage);

  // 1. Recall. One embedder serves the whole turn, so its vectors are only ever compared with
  // each other. If it fails here, before anything depends on it, the turn starts over with the fallback.
  const embedTurn = async (embedder: Embedder) => {
    const embedded = await ensureEmbedded(embedder, input.memories);
    const [queryVector = []] = await embedder.embed([text]);
    return { embedder, embedded, queryVector };
  };
  const { embedder, embedded, queryVector } = await embedTurn(deps.embedder).catch((error) => {
    if (!deps.fallbackEmbedder || deps.fallbackEmbedder === deps.embedder) throw error;
    return embedTurn(deps.fallbackEmbedder);
  });
  const ranked = retrieve(queryVector, embedded.memories, {
    now: startedAt,
    model: embedder.id,
    minRelevance: embedder.calibration.minRelevance,
  });

  // 2. Reply.
  const prompt = buildPrompt({
    persona: input.companion,
    userName: input.userName,
    memories: ranked.map((item) => item.memory),
    history: input.history.map((message) => ({ role: message.role, content: message.text })),
    userMessage: text,
  });
  const outcome = await api.chat(prompt.messages, input.onDelta);
  // Taken as soon as the stream ends, so "reply time" does not include memory extraction.
  const repliedAt = deps.now();
  const posted = outcome.kind === 'reply' || outcome.posted;

  const trace: Trace =
    outcome.kind === 'reply'
      ? {
          provider: outcome.provider,
          providerLabel: outcome.providerLabel,
          model: outcome.model,
          latencyMs: repliedAt - startedAt,
          promptTokens: outcome.usage?.promptTokens ?? prompt.breakdown.totalTokens,
          completionTokens: outcome.usage?.completionTokens ?? estimateTokens(outcome.text),
          tokensEstimated: !outcome.usage,
          truncated: outcome.truncated,
        }
      : {
          provider: 'scripted',
          providerLabel: 'Scripted reply (no model)',
          latencyMs: repliedAt - startedAt,
          promptTokens: 0,
          completionTokens: 0,
          tokensEstimated: false,
          truncated: false,
        };

  // What the learning step will send is decided here, before anything is stored, so that the
  // record saved with the reply already names it. If the page is closed in between, the record
  // says a request was made that may not have been, never the other way round.
  const worthRemembering = salience(text).worthRemembering;
  const known =
    worthRemembering && outcome.kind === 'reply'
      ? relatedKnown(queryVector, embedded.memories, embedder)
      : null;
  const extractionRequest: Inspection['extractionRequest'] = known && {
    known: known.map((memory) => ({ memoryId: memory.id, text: memory.text })),
    tokens: estimateTokens(text) + known.reduce((sum, memory) => sum + estimateTokens(memory.text), 0),
  };

  let inspection: Inspection = {
    used: ranked.map((item) => ({
      memoryId: item.memory.id,
      text: item.memory.text,
      type: item.memory.type,
      relevance: item.relevance,
      recency: item.recency,
      importance: item.importance,
      score: item.score,
    })),
    saved: [],
    // The prompt left the browser whenever the request was posted, whether or not a model answered.
    sent: posted ? prompt.breakdown : null,
    delivery: outcome.kind === 'reply' ? 'answered' : posted ? 'no-reply' : 'not-sent',
    extractionRequest,
    trace,
    // Until the learning step has finished, the record says so instead of claiming an outcome.
    extraction: known ? 'pending' : 'skipped',
    embedder: embedder.id,
  };

  // A reply written by a model is saved before learning starts, so a reload or a
  // failure during extraction cannot lose a reply that is already on screen.
  let reply: StoredMessage | null = null;
  if (outcome.kind === 'reply') {
    reply = {
      id: deps.newId(),
      companionId,
      role: 'assistant',
      text: outcome.text,
      createdAt: stampOr(repliedAt),
      inspection,
    };
    await store.saveMessage(reply);
  }

  // 3. Learn.
  let candidates: MemoryCandidate[] = [];
  let extraction: Inspection['extraction'] = 'skipped';
  if (worthRemembering) {
    const viaModel = known ? await api.extract(text, known) : null;
    if (viaModel) {
      candidates = viaModel;
      extraction = 'model';
    } else {
      candidates = extractCandidates(text);
      extraction = 'rules';
    }
  }
  // If the embedder fails this late, the new memories are stored without a vector and get one on
  // the next turn. Only the check for near-repeats is lost for this message.
  const candidateVectors =
    candidates.length > 0 ? await embedder.embed(candidates.map((c) => c.text)).catch(() => []) : [];
  const learned = reconcile(
    embedded.memories,
    candidates.map((cand, index) => {
      const vector = candidateVectors[index];
      return vector ? { ...cand, embedding: { model: embedder.id, vector } } : cand;
    }),
    {
      now: startedAt,
      companionId,
      messageId: userMessage.id,
      newId: deps.newId,
      duplicateThreshold: embedder.calibration.duplicate,
    },
  );

  // Recalled memories get their statistics updated, unless this turn replaced them.
  const recalled = new Map(
    markRecalled(
      ranked.map((item) => item.memory),
      startedAt,
    ).map((memory) => [memory.id, memory]),
  );
  // Vectors from an embedder that does not store them were for this turn only. Each memory goes
  // back to storage with the vector it had before, so falling back never overwrites the model's vectors.
  const storedVector = new Map(input.memories.map((memory) => [memory.id, memory.embedding]));
  const forStorage = (memory: Memory): Memory => {
    if (embedder.storesVectors) return memory;
    const { embedding: _turnOnly, ...rest } = memory;
    const kept = storedVector.get(memory.id);
    return kept ? { ...rest, embedding: kept } : rest;
  };
  const memories = learned.memories.map((memory) => {
    const bumped = recalled.get(memory.id);
    return forStorage(
      bumped && memory.status === 'active'
        ? { ...memory, recallCount: bumped.recallCount, lastRecalledAt: startedAt }
        : memory,
    );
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
  inspection = { ...inspection, saved, extraction };

  const finalReply: StoredMessage = reply
    ? { ...reply, inspection }
    : {
        id: deps.newId(),
        companionId,
        role: 'assistant',
        // With no model, the reply itself reports what the memory system did.
        text: demoReply({
          userName: input.userName,
          saved: learned.added.map((memory) => memory.text),
          used: ranked.map((item) => item.memory.text),
        }),
        createdAt: deps.stamp ? deps.stamp() : deps.now(),
        inspection,
      };

  // Persist only what changed.
  const changedIds = new Set<string>([
    ...(embedder.storesVectors ? embedded.changed.map((memory) => memory.id) : []),
    ...ranked.map((item) => item.memory.id),
    ...learned.added.map((memory) => memory.id),
    ...learned.replaced.map(({ old }) => old.id),
    ...learned.reinforced.map((memory) => memory.id),
  ]);
  const changedMemories = memories.filter((memory) => changedIds.has(memory.id));
  await store.saveMemories(changedMemories);
  await store.saveMessage(finalReply);

  const result: SendResult = { userMessage, reply: finalReply, changedMemories, memories };
  if (outcome.kind === 'unavailable') result.unavailable = outcome;
  return result;
}
