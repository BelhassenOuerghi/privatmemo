import { DEMO_NOTICE, type Embedder, HashingEmbedder, type Memory, STARTER_PERSONAS } from '@privatmemo/core';
import { describe, expect, it } from 'vitest';
import type { ApiClient, ChatOutcome } from '../src/lib/api';
import { type ChatDeps, ensureEmbedded, relatedKnown, sendMessage } from '../src/lib/chatController';
import { InMemoryStore, type StoredMessage } from '../src/storage/store';
import { HAS_PASS } from './fakeAccess';

const mira = STARTER_PERSONAS[0];
if (!mira) throw new Error('missing starter persona');

const NO_MODEL: ChatOutcome = { kind: 'unavailable', reason: 'no_model', posted: true };
const OFFLINE: ChatOutcome = { kind: 'unavailable', reason: 'offline', posted: false };

function fakeApi(
  overrides: Partial<ApiClient> = {},
): ApiClient & { chatCalls: unknown[]; extractCalls: unknown[] } {
  const chatCalls: unknown[] = [];
  const extractCalls: unknown[] = [];
  return {
    ...HAS_PASS,
    chatCalls,
    extractCalls,
    async chat(messages, onDelta) {
      chatCalls.push(messages);
      return overrides.chat ? overrides.chat(messages, onDelta) : NO_MODEL;
    },
    async extract(message, known) {
      extractCalls.push({ message, known });
      return overrides.extract ? overrides.extract(message, known) : null;
    },
    async health() {
      return null;
    },
  };
}

function setup(api: ApiClient = fakeApi()) {
  let clock = Date.UTC(2026, 10, 29, 12);
  let id = 0;
  const store = new InMemoryStore();
  const deps: ChatDeps = {
    store,
    api,
    embedder: new HashingEmbedder(),
    now: () => {
      clock += 1000;
      return clock;
    },
    newId: () => `id-${++id}`,
  };
  const state = { history: [] as StoredMessage[], memories: [] as Memory[] };
  const send = async (text: string) => {
    const result = await sendMessage(deps, {
      text,
      companion: mira as NonNullable<typeof mira>,
      userName: 'Alex',
      history: state.history,
      memories: state.memories,
    });
    state.history = [...state.history, result.userMessage, result.reply];
    state.memories = result.memories;
    return result;
  };
  return { deps, store, state, send };
}

const active = (memories: Memory[]) => memories.filter((m) => m.status === 'active').map((m) => m.text);

describe('sendMessage without a model', () => {
  it('learns from the message with the rule-based extractor and says the reply is scripted', async () => {
    const { send, store } = setup();
    const result = await send("I'm a data analyst and I want to move into machine learning within a year.");

    expect(active(result.memories)).toEqual([
      'Is a data analyst',
      'Wants to move into machine learning within a year',
    ]);
    expect(result.reply.text).toContain('I have kept 2 things');
    expect(result.reply.text.endsWith(DEMO_NOTICE)).toBe(true);
    expect(result.unavailable).toEqual(NO_MODEL);

    const inspection = result.reply.inspection;
    expect(inspection?.extraction).toBe('rules');
    expect(inspection?.saved.map((s) => s.change)).toEqual(['new', 'new']);
    expect(inspection?.used).toEqual([]);
    // The prompt was posted even though no model answered, and the record says so.
    expect(inspection?.sent?.totalTokens).toBeGreaterThan(0);
    expect(inspection?.delivery).toBe('no-reply');
    expect(inspection?.extractionRequest).toBeNull();
    expect(inspection?.trace.provider).toBe('scripted');

    const stored = await store.load();
    expect(stored.messages.map((m) => m.role)).toEqual(['user', 'assistant']);
    expect(stored.memories).toHaveLength(2);
    // Word-matching vectors are cheap to recompute, so they are used for the turn and not stored.
    expect(stored.memories.every((m) => m.embedding === undefined)).toBe(true);
  });

  it('recalls what it learned earlier and counts the recall', async () => {
    const { send, store } = setup();
    await send('I want to move into machine learning within a year.');
    const result = await send('Which machine learning course should I start with?');

    const used = result.reply.inspection?.used ?? [];
    expect(used.map((u) => u.text)).toEqual(['Wants to move into machine learning within a year']);
    expect(used[0]?.score).toBeGreaterThan(0);
    expect(result.reply.text).toContain('this looked relevant');
    // A question teaches nothing new.
    expect(result.reply.inspection?.saved).toEqual([]);

    const goal = (await store.load()).memories[0];
    expect(goal?.recallCount).toBe(1);
    expect(goal?.lastRecalledAt).toBeDefined();
  });

  it('replaces a memory when the user contradicts it and records what it replaced', async () => {
    const { send, store } = setup();
    await send('I live in Lisbon.');
    const result = await send('I moved to Berlin last month.');

    expect(active(result.memories)).toEqual(['Lives in Berlin']);
    expect(result.reply.inspection?.saved).toEqual([
      expect.objectContaining({
        text: 'Lives in Berlin',
        change: 'replaced',
        replacedText: 'Lives in Lisbon',
      }),
    ]);

    const stored = (await store.load()).memories;
    const lisbon = stored.find((m) => m.text === 'Lives in Lisbon');
    const berlin = stored.find((m) => m.text === 'Lives in Berlin');
    expect(lisbon?.status).toBe('replaced');
    expect(lisbon?.replacedBy).toBe(berlin?.id);
  });

  it('reinforces instead of duplicating when the same thing is said twice', async () => {
    const { send } = setup();
    await send("I'm vegetarian.");
    const result = await send("I'm vegetarian.");
    expect(result.memories).toHaveLength(1);
    expect(result.reply.inspection?.saved.map((s) => s.change)).toEqual(['reinforced']);
  });

  it('skips extraction for small talk', async () => {
    const { send } = setup();
    const result = await send('ok thanks');
    expect(result.memories).toEqual([]);
    expect(result.reply.inspection?.extraction).toBe('skipped');
    expect(result.reply.text).toContain('nothing in that message to remember');
  });
});

describe('sendMessage with a model', () => {
  const reply: ChatOutcome = {
    kind: 'reply',
    text: 'Noted. What have you tried so far?',
    provider: 'groq',
    providerLabel: 'Groq',
    model: 'some-model',
    usage: { promptTokens: 120, completionTokens: 9 },
    truncated: false,
  };

  it('uses the model for the reply and for extraction, and records what was sent', async () => {
    const api = fakeApi({
      chat: async (_messages, onDelta) => {
        onDelta?.('Noted.');
        return reply;
      },
      extract: async () => [
        { text: 'Works as a data analyst', type: 'fact', importance: 0.8, attribute: 'occupation' },
      ],
    });
    const { deps, state } = setup(api);
    const partials: string[] = [];
    const result = await sendMessage(deps, {
      text: "I'm a data analyst.",
      companion: mira,
      userName: 'Alex',
      history: state.history,
      memories: state.memories,
      onDelta: (text) => partials.push(text),
    });

    expect(partials).toEqual(['Noted.']);
    expect(result.reply.text).toBe(reply.text);
    expect(result.unavailable).toBeUndefined();
    expect(active(result.memories)).toEqual(['Works as a data analyst']);

    const inspection = result.reply.inspection;
    expect(inspection?.extraction).toBe('model');
    expect(inspection?.trace).toMatchObject({
      provider: 'groq',
      model: 'some-model',
      promptTokens: 120,
      completionTokens: 9,
      tokensEstimated: false,
    });
    expect(inspection?.sent?.totalTokens).toBeGreaterThan(0);

    const [system, last] =
      [api.chatCalls[0] as { role: string; content: string }[]].map((m) => [m[0], m.at(-1)])[0] ?? [];
    expect(system?.content).toContain('You are Mira');
    expect(last).toEqual({ role: 'user', content: "I'm a data analyst." });
  });

  it('falls back to the rules when the model cannot extract', async () => {
    const api = fakeApi({ chat: async () => reply, extract: async () => null });
    const { send } = setup(api);
    const result = await send("I'm vegetarian.");
    expect(result.reply.inspection?.extraction).toBe('rules');
    expect(active(result.memories)).toEqual(['Is vegetarian']);
  });

  it('estimates token counts when the provider reports none', async () => {
    const { usage: _usage, ...withoutUsage } = reply;
    const api = fakeApi({ chat: async () => withoutUsage as ChatOutcome });
    const { send } = setup(api);
    const trace = (await send('Hello there, how are you today?')).reply.inspection?.trace;
    expect(trace?.tokensEstimated).toBe(true);
    expect(trace?.promptTokens).toBeGreaterThan(0);
    expect(trace?.completionTokens).toBeGreaterThan(0);
  });

  it('sends the model the memories it recalled and the earlier turns', async () => {
    const api = fakeApi({ chat: async () => reply });
    const { send } = setup(api);
    await send('I want to move into machine learning within a year.');
    await send('Which machine learning course should I start with?');

    const second = api.chatCalls[1] as { role: string; content: string }[];
    expect(second[0]?.content).toContain('- Wants to move into machine learning within a year (goal)');
    expect(second.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'user']);
  });
});

describe('what leaves the browser is recorded', () => {
  const reply: ChatOutcome = {
    kind: 'reply',
    text: 'Noted.',
    provider: 'groq',
    providerLabel: 'Groq',
    model: 'some-model',
    truncated: false,
  };

  it('records nothing as sent when the server could not be reached', async () => {
    const { send } = setup(fakeApi({ chat: async () => OFFLINE }));
    const inspection = (await send("I'm vegetarian.")).reply.inspection;
    expect(inspection?.sent).toBeNull();
    expect(inspection?.delivery).toBe('not-sent');
    expect(inspection?.extractionRequest).toBeNull();
    expect(inspection?.extraction).toBe('rules');
  });

  it('records a reply scripted for want of a pass as never sent, and one the server refused as sent', async () => {
    const notSent = setup(
      fakeApi({ chat: async () => ({ kind: 'unavailable', reason: 'no_pass', posted: false }) }),
    );
    const record = (await notSent.send("I'm vegetarian.")).reply.inspection;
    expect(record?.delivery).toBe('no-pass');
    expect(record?.sent).toBeNull();
    expect(record?.extractionRequest).toBeNull();
    expect(record?.extraction).toBe('rules');

    const refused = setup(
      fakeApi({ chat: async () => ({ kind: 'unavailable', reason: 'no_pass', posted: true }) }),
    );
    const sent = (await refused.send("I'm vegetarian.")).reply.inspection;
    expect(sent?.delivery).toBe('no-reply');
    expect(sent?.sent).not.toBeNull();
  });

  it('never offers unrelated memories to the extractor', async () => {
    const api = fakeApi({ chat: async () => reply, extract: async () => [] });
    const { send, state, deps } = setup(api);
    const embedder = deps.embedder as HashingEmbedder;
    state.memories = [
      'Takes medication for anxiety',
      'Is going through a divorce',
      'Is allergic to peanuts',
    ].map(
      (text, index): Memory => ({
        id: `private-${index}`,
        text,
        type: 'fact',
        importance: 0.9,
        createdAt: 0,
        recallCount: 0,
        status: 'active',
        companionId: 'mira',
        embedding: { model: embedder.id, vector: embedder.embedOne(text) },
      }),
    );

    const result = await send('I want to learn the violin this year.');
    expect(api.extractCalls).toEqual([{ message: 'I want to learn the violin this year.', known: [] }]);
    expect(result.reply.inspection?.extractionRequest).toEqual({ known: [], tokens: expect.any(Number) });
    expect(result.reply.inspection?.delivery).toBe('answered');
  });

  it('offers a related memory, and counts it in the record', async () => {
    const api = fakeApi({
      chat: async () => reply,
      extract: async (message) =>
        message === 'I live in Lisbon.'
          ? [{ text: 'Lives in Lisbon', type: 'fact', importance: 0.66, attribute: 'location' }]
          : [],
    });
    const { send } = setup(api);
    await send('I live in Lisbon.');
    const result = await send('I moved from Lisbon to Berlin last month.');
    const second = api.extractCalls[1] as { known: { text: string }[] };
    expect(second.known.map((k) => k.text)).toEqual(['Lives in Lisbon']);
    // The record names every memory that went with the request, by id and by text.
    expect(result.reply.inspection?.extractionRequest?.known).toEqual([
      { memoryId: expect.any(String), text: 'Lives in Lisbon' },
    ]);
  });

  it('writes the extraction request into the stored record before the request is made', async () => {
    let storedWhenAsked: unknown = 'extract was never called';
    const store = new InMemoryStore();
    const api = fakeApi({
      chat: async () => reply,
      extract: async () => {
        // What a reload at this moment would find.
        const saved = (await store.load()).messages.find((message) => message.role === 'assistant');
        storedWhenAsked = saved?.inspection?.extractionRequest;
        return [];
      },
    });
    const { deps, send } = setup(api);
    deps.store = store;
    await send('I live in Lisbon.');
    expect(storedWhenAsked).toEqual({ known: [], tokens: expect.any(Number) });
  });

  it('marks the stored record as unfinished until learning is done, so an interrupted turn does not claim an outcome', async () => {
    const store = new InMemoryStore();
    const api = fakeApi({
      chat: async () => reply,
      extract: async () => [{ text: 'Lives in Lisbon', type: 'fact', importance: 0.66 }],
    });
    const { deps, send } = setup(api);
    deps.store = store;
    // Learning fails after the extraction request has gone out.
    store.saveMemories = async () => {
      throw new Error('QuotaExceededError');
    };
    await expect(send('I live in Lisbon.')).rejects.toThrow('QuotaExceededError');

    const saved = (await store.load()).messages.find((message) => message.role === 'assistant');
    expect(saved?.inspection).toMatchObject({
      extraction: 'pending',
      extractionRequest: { known: [] },
      saved: [],
    });
  });

  it('sends the extractor only the id and the text of a known memory', async () => {
    const api = fakeApi({
      chat: async () => reply,
      extract: async (message) =>
        message === 'I live in Lisbon.'
          ? [{ text: 'Lives in Lisbon', type: 'fact', importance: 0.66, attribute: 'location' }]
          : [],
    });
    const { send } = setup(api);
    await send('I live in Lisbon.');
    await send('I moved from Lisbon to Berlin last month.');
    const second = api.extractCalls[1] as { known: Record<string, unknown>[] };
    expect(second.known).toEqual([{ id: expect.any(String), text: 'Lives in Lisbon' }]);
  });

  it('makes no extraction request for small talk', async () => {
    const api = fakeApi({ chat: async () => reply });
    const { send } = setup(api);
    const result = await send('ok thanks');
    expect(api.extractCalls).toEqual([]);
    expect(result.reply.inspection?.extractionRequest).toBeNull();
  });
});

describe('a reply survives trouble after it was written', () => {
  const reply: ChatOutcome = {
    kind: 'reply',
    text: 'Here is my answer.',
    provider: 'groq',
    providerLabel: 'Groq',
    model: 'some-model',
    truncated: false,
  };

  it('is already stored while extraction is still running', async () => {
    let release: (value: null) => void = () => {};
    const api = fakeApi({
      chat: async () => reply,
      extract: () =>
        new Promise((resolve) => {
          release = resolve;
        }),
    });
    const { send, store } = setup(api);
    const pending = send("I'm vegetarian.");
    await new Promise((resolve) => setTimeout(resolve, 10));

    const during = await store.load();
    expect(during.messages.map((m) => [m.role, m.text])).toEqual([
      ['user', "I'm vegetarian."],
      ['assistant', 'Here is my answer.'],
    ]);

    release(null);
    const result = await pending;
    expect(result.reply.inspection?.saved).toHaveLength(1);
    expect((await store.load()).messages).toHaveLength(2);
  });

  it('is kept when saving memories fails', async () => {
    const { send, store } = setup(fakeApi({ chat: async () => reply }));
    store.saveMemories = async () => {
      throw new Error('QuotaExceededError');
    };
    await expect(send("I'm vegetarian.")).rejects.toThrow('QuotaExceededError');
    expect((await store.load()).messages.map((m) => m.role)).toEqual(['user', 'assistant']);
  });

  it('records that it was cut off', async () => {
    const { send } = setup(fakeApi({ chat: async () => ({ ...reply, truncated: true }) as ChatOutcome }));
    expect((await send('Hello there, how are you?')).reply.inspection?.trace.truncated).toBe(true);
  });

  it('measures reply time up to the end of the stream, not the end of extraction', async () => {
    // The test clock advances one second per reading: one at the start, one when the stream ends.
    const api = fakeApi({ chat: async () => reply, extract: async () => [] });
    const { send } = setup(api);
    expect((await send("I'm vegetarian.")).reply.inspection?.trace.latencyMs).toBe(1000);
  });
});

describe('similarity cut-offs', () => {
  const reply: ChatOutcome = {
    kind: 'reply',
    text: 'Noted.',
    provider: 'groq',
    providerLabel: 'Groq',
    model: 'some-model',
    truncated: false,
  };
  const hashing = new HashingEmbedder();
  /** The hashing embedder under another name, with cut-offs of the test's choosing. */
  const calibrated = (calibration: Embedder['calibration']): Embedder => ({
    id: 'calibrated-test',
    dim: hashing.dim,
    calibration,
    storesVectors: true,
    embed: (texts) => hashing.embed(texts),
  });
  const lisbon = (embedder: Embedder): Memory => ({
    id: 'lisbon',
    text: 'Lives in Lisbon',
    type: 'fact',
    importance: 0.7,
    createdAt: 0,
    recallCount: 0,
    status: 'active',
    companionId: 'mira',
    embedding: { model: embedder.id, vector: hashing.embedOne('Lives in Lisbon') },
  });

  it('come from the embedder: the same memory is recalled or not depending on its recall cut-off', async () => {
    for (const [minRelevance, recalled] of [
      [0.05, ['Lives in Lisbon']],
      [0.99, []],
    ] as const) {
      const { deps, state, send } = setup();
      deps.embedder = calibrated({ minRelevance, related: 0.2, duplicate: 0.92 });
      state.memories = [lisbon(deps.embedder)];
      const result = await send('What is the weather in Lisbon like?');
      expect(result.reply.inspection?.used.map((used) => used.text)).toEqual(recalled);
    }
  });

  it('come from the embedder: a memory is offered to the extractor or not depending on its related cut-off', async () => {
    for (const [related, offered] of [
      [0.05, ['Lives in Lisbon']],
      [0.99, []],
    ] as const) {
      const api = fakeApi({ chat: async () => reply, extract: async () => [] });
      const { deps, state, send } = setup(api);
      deps.embedder = calibrated({ minRelevance: 0.2, related, duplicate: 0.92 });
      state.memories = [lisbon(deps.embedder)];
      await send('I moved from Lisbon to Berlin last month.');
      const [call] = api.extractCalls as { known: { text: string }[] }[];
      expect(call?.known.map((known) => known.text)).toEqual(offered);
    }
  });

  it('come from the embedder: a near-repeat is merged or kept depending on its duplicate cut-off', async () => {
    for (const [duplicate, count] of [
      [0.5, 1],
      [0.999, 2],
    ] as const) {
      const api = fakeApi({
        chat: async () => reply,
        extract: async () => [{ text: 'Lives in Lisbon, Portugal', type: 'fact', importance: 0.7 }],
      });
      const { deps, state, send } = setup(api);
      deps.embedder = calibrated({ minRelevance: 0.2, related: 0.2, duplicate });
      state.memories = [lisbon(deps.embedder)];
      const result = await send('I live in Lisbon, Portugal.');
      expect(active(result.memories)).toHaveLength(count);
    }
  });
});

describe('relatedKnown', () => {
  it('only compares vectors made by the embedder that made the query', () => {
    const embedder = new HashingEmbedder();
    const vector = embedder.embedOne('Lives in Lisbon');
    const memory = (id: string, model: string): Memory => ({
      id,
      text: 'Lives in Lisbon',
      type: 'fact',
      importance: 0.7,
      createdAt: 0,
      recallCount: 0,
      status: 'active',
      companionId: 'mira',
      embedding: { model, vector },
    });
    // Same numbers, same length, but one was made by another embedder: its numbers mean nothing here.
    const known = relatedKnown(
      vector,
      [memory('mine', embedder.id), memory('other', 'another-model')],
      embedder,
    );
    expect(known).toEqual([{ id: 'mine', text: 'Lives in Lisbon' }]);
  });
});

describe('which embedder a turn uses, and what it stores', () => {
  const hashing = new HashingEmbedder();
  /** Stands in for the sentence model: stores its vectors, and can be made to fail. */
  const model = (failFromCall = Number.POSITIVE_INFINITY) => {
    let calls = 0;
    const embedder: Embedder & { calls: () => number } = {
      id: 'model-test',
      dim: hashing.dim,
      calibration: hashing.calibration,
      storesVectors: true,
      calls: () => calls,
      async embed(texts) {
        calls += 1;
        if (calls >= failFromCall) throw new Error('the sentence model stopped answering');
        return hashing.embed(texts);
      },
    };
    return embedder;
  };
  const lisbon: Memory = {
    id: 'lisbon',
    text: 'Lives in Lisbon',
    type: 'fact',
    importance: 0.7,
    createdAt: 0,
    recallCount: 0,
    status: 'active',
    companionId: 'mira',
    embedding: { model: 'model-test', vector: hashing.embedOne('Lives in Lisbon') },
  };

  it('stores the vectors of an embedder that keeps them, also for new memories', async () => {
    const { deps, send, store } = setup();
    deps.embedder = model();
    await send('I live in Lisbon.');
    const stored = (await store.load()).memories;
    expect(stored).toHaveLength(1);
    expect(stored[0]?.embedding).toMatchObject({ model: 'model-test' });
  });

  it('falls back for the whole turn when the embedder fails at the start, and leaves stored vectors alone', async () => {
    const { deps, state, send, store } = setup();
    await store.saveMemories([lisbon]);
    state.memories = [lisbon];
    deps.embedder = model(1);
    deps.fallbackEmbedder = hashing;

    const result = await send('What is the weather in Lisbon like?');

    // The turn worked, on word matching, and still recalled the memory.
    expect(result.reply.inspection?.embedder).toBe(hashing.id);
    expect(result.reply.inspection?.used.map((used) => used.text)).toEqual(['Lives in Lisbon']);
    // The memory keeps the model's vector, in what is returned and in what is stored.
    expect(result.memories[0]?.embedding).toEqual(lisbon.embedding);
    const [stored] = (await store.load()).memories;
    expect(stored?.embedding).toEqual(lisbon.embedding);
    expect(stored?.recallCount).toBe(1);
  });

  it('fails the turn when the embedder fails and there is nothing to fall back to', async () => {
    const { deps, send } = setup();
    deps.embedder = model(1);
    await expect(send('I live in Lisbon.')).rejects.toThrow('stopped answering');
  });

  it('keeps a new memory without a vector when the embedder fails after the reply', async () => {
    const { deps, send, store } = setup();
    // Call 1 embeds the message; call 2 would embed what was learned from it.
    deps.embedder = model(2);
    deps.fallbackEmbedder = hashing;
    const result = await send('I live in Lisbon.');
    expect(active(result.memories)).toEqual(['Lives in Lisbon']);
    expect((await store.load()).memories[0]?.embedding).toBeUndefined();

    // The next turn gives it one.
    deps.embedder = model();
    await send('What is the weather in Lisbon like?');
    expect((await store.load()).memories[0]?.embedding).toMatchObject({ model: 'model-test' });
  });

  it("gives memories the model's vectors once the model is the embedder, and stores them", async () => {
    const { deps, state, send, store } = setup();
    const plain: Memory = { ...lisbon, id: 'plain' };
    delete plain.embedding;
    await store.saveMemories([plain]);
    state.memories = [plain];
    deps.embedder = model();
    await send('Tell me a joke.');
    expect((await store.load()).memories[0]?.embedding).toMatchObject({ model: 'model-test' });
  });
});

describe('ensureEmbedded', () => {
  it('re-embeds memories that came from another embedder, and leaves the rest alone', async () => {
    const embedder = new HashingEmbedder();
    const base: Memory = {
      id: 'a',
      text: 'Is vegetarian',
      type: 'fact',
      importance: 0.7,
      createdAt: 0,
      recallCount: 0,
      status: 'active',
      companionId: 'mira',
    };
    const current: Memory = {
      ...base,
      id: 'b',
      embedding: { model: embedder.id, vector: embedder.embedOne('x') },
    };
    const other: Memory = { ...base, id: 'c', embedding: { model: 'another-model', vector: [1, 2, 3] } };
    const replaced: Memory = { ...base, id: 'd', status: 'replaced' };

    const result = await ensureEmbedded(embedder, [base, current, other, replaced]);
    expect(result.changed.map((m) => m.id)).toEqual(['a', 'c']);
    expect(result.memories.find((m) => m.id === 'c')?.embedding?.model).toBe(embedder.id);
    expect(result.memories.find((m) => m.id === 'b')).toBe(current);
    expect(result.memories.find((m) => m.id === 'd')?.embedding).toBeUndefined();
  });
});
