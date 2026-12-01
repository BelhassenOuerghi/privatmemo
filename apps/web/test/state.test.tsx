import {
  createExport,
  type Embedder,
  HashingEmbedder,
  type Memory,
  STARTER_PERSONAS,
} from '@privatmemo/core';
import { renderToString } from 'react-dom/server';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { createEmbedderSwitch } from '../src/embedding/embedderSwitch';
import { sharedActivity } from '../src/lib/activity';
import type { ApiClient, ChatOutcome } from '../src/lib/api';
import { monotonicClock } from '../src/lib/clock';
import { type AppContextValue, AppProvider, useApp } from '../src/state';
import { type AppData, InMemoryStore } from '../src/storage/store';
import { HAS_PASS } from './fakeAccess';

const embedder = new HashingEmbedder();

const lisbon: Memory = {
  id: 'lisbon',
  text: 'Lives in Lisbon',
  type: 'fact',
  attribute: 'location',
  importance: 0.66,
  createdAt: 1,
  recallCount: 0,
  status: 'active',
  companionId: 'mira',
  embedding: { model: embedder.id, vector: embedder.embedOne('Lives in Lisbon') },
};

const initial = (): AppData => ({
  profile: { name: 'Alex', createdAt: 1, activeCompanionId: 'mira', tourStep: 0 },
  companions: [...STARTER_PERSONAS],
  messages: [],
  memories: [lisbon],
});

const reply: ChatOutcome = {
  kind: 'reply',
  text: 'Noted.',
  provider: 'groq',
  providerLabel: 'Groq',
  model: 'some-model',
  truncated: false,
};

/** Hands the context value to the test. */
function Grab({ onValue }: { onValue: (value: AppContextValue) => void }) {
  onValue(useApp());
  return null;
}

/** Renders the provider once and hands back its actions, backed by a store that holds the same data. */
async function setup(chat: ApiClient['chat'], more: Partial<ApiClient> = {}) {
  const store = new InMemoryStore();
  const data = initial();
  await store.replaceAll(data);
  const api: ApiClient = { ...HAS_PASS, chat, extract: async () => [], health: async () => null, ...more };
  let captured: AppContextValue | null = null;
  renderToString(
    <AppProvider
      services={{
        store,
        api,
        embedders: createEmbedderSwitch(embedder, null),
        activity: sharedActivity().tab(),
      }}
      initialData={data}
    >
      <Grab
        onValue={(value) => {
          captured = value;
        }}
      />
    </AppProvider>,
  );
  if (!captured) throw new Error('context was not captured');
  return { store, app: captured as AppContextValue };
}

const tick = () => new Promise((resolve) => setTimeout(resolve, 5));

describe('while a reply is being written', () => {
  it('ignores forget, erase, import and a companion switch, so the reply cannot undo them', async () => {
    let finish: (outcome: ChatOutcome) => void = () => {};
    const { app, store } = await setup(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );

    const sending = app.send('Do I still live in Lisbon?');
    await tick();

    await app.forget('lisbon');
    await app.eraseEverything();
    await app.selectCompanion('kenji');
    await app.importData(
      createExport({
        profileName: 'Someone else',
        companions: [],
        memories: [],
        messages: [],
        now: new Date(0),
      }),
    );

    const during = await store.load();
    expect(during.profile).toMatchObject({ name: 'Alex', activeCompanionId: 'mira' });
    expect(during.memories.map((m) => m.id)).toEqual(['lisbon']);

    finish(reply);
    await sending;
    const after = await store.load();
    expect(after.messages.map((m) => m.role)).toEqual(['user', 'assistant']);
    expect(after.memories.find((m) => m.id === 'lisbon')?.recallCount).toBe(1);
  });

  it('accepts those actions again once the reply is done', async () => {
    const { app, store } = await setup(async () => reply);
    await app.send('Hello there, how are you today?');
    await app.forget('lisbon');
    expect((await store.load()).memories).toEqual([]);
  });

  it('ignores a second send until the first has finished', async () => {
    let calls = 0;
    let finish: (outcome: ChatOutcome) => void = () => {};
    const { app, store } = await setup(() => {
      calls += 1;
      return new Promise((resolve) => {
        finish = resolve;
      });
    });
    const first = app.send('First message for today.');
    await tick();
    await app.send('Second message, sent too early.');
    finish(reply);
    await first;
    expect(calls).toBe(1);
    expect((await store.load()).messages.filter((m) => m.role === 'user')).toHaveLength(1);
  });
});

describe('when something fails', () => {
  it('does not reject, and keeps the message that was already saved', async () => {
    const { app, store } = await setup(async () => reply);
    store.saveMemories = async () => {
      throw new Error('QuotaExceededError');
    };
    await expect(app.send('I moved to Berlin last month.')).resolves.toBeUndefined();
    expect((await store.load()).messages.map((m) => m.role)).toEqual(['user', 'assistant']);

    // The app is usable again afterwards.
    store.saveMemories = InMemoryStore.prototype.saveMemories.bind(store);
    await app.send('I am vegetarian.');
    expect((await store.load()).messages.filter((m) => m.role === 'user')).toHaveLength(2);
  });
});

describe('import', () => {
  it('stores what the file holds, without duplicates, and activates a companion that exists', async () => {
    const { app, store } = await setup(async () => reply);
    const file = createExport({
      profileName: 'Sam',
      companions: [...STARTER_PERSONAS].slice(1),
      memories: [
        { ...lisbon, id: 'dup', text: 'First copy' },
        { ...lisbon, id: 'dup', text: 'Second copy' },
      ],
      messages: [],
      now: new Date(0),
    });
    await app.importData(file);

    const stored = await store.load();
    expect(stored.memories).toHaveLength(1);
    expect(stored.memories[0]).not.toHaveProperty('embedding');
    expect(stored.profile?.name).toBe('Sam');
    expect(stored.companions.map((c) => c.id)).toContain(stored.profile?.activeCompanionId);
  });
});

describe('message order', () => {
  afterEach(() => vi.restoreAllMocks());

  it('gives a message and its reply different timestamps even when the clock does not move', async () => {
    // A scripted reply needs no network, so both can be written within one millisecond.
    vi.spyOn(Date, 'now').mockReturnValue(1_800_000_000_000);
    const { app, store } = await setup(async () => ({
      kind: 'unavailable',
      reason: 'offline',
      posted: false,
    }));
    await app.send('I live in Lisbon.');
    await app.send('I moved to Berlin last month.');

    const stored = (await store.load()).messages;
    expect(stored.map((message) => message.role)).toEqual(['user', 'assistant', 'user', 'assistant']);
    const stamps = stored.map((message) => message.createdAt);
    expect(new Set(stamps).size).toBe(4);
    expect(stamps).toEqual([...stamps].sort((a, b) => a - b));
  });
});

describe('monotonicClock', () => {
  it('follows the real clock while it moves', () => {
    const times = [10, 20, 35];
    const clock = monotonicClock(() => times.shift() ?? 0);
    expect([clock(), clock(), clock()]).toEqual([10, 20, 35]);
  });

  it('steps forward by one when the real clock stands still or goes back', () => {
    const times = [10, 10, 10, 4, 50];
    const clock = monotonicClock(() => times.shift() ?? 0);
    expect([clock(), clock(), clock(), clock(), clock()]).toEqual([10, 11, 12, 13, 50]);
  });
});

describe('how memories are found', () => {
  it('reports the recall mode, and uses whichever embedder is current when a message is sent', async () => {
    const store = new InMemoryStore();
    const data = initial();
    await store.replaceAll(data);
    const model: Embedder = {
      id: 'model-test',
      dim: embedder.dim,
      calibration: embedder.calibration,
      storesVectors: true,
      embed: (texts) => embedder.embed(texts),
    };
    const embedders = createEmbedderSwitch(embedder, async () => model);
    const api: ApiClient = {
      ...HAS_PASS,
      chat: async () => reply,
      extract: async () => [],
      health: async () => null,
    };
    let captured: AppContextValue | null = null;
    renderToString(
      <AppProvider services={{ store, api, embedders, activity: sharedActivity().tab() }} initialData={data}>
        <Grab
          onValue={(value) => {
            captured = value;
          }}
        />
      </AppProvider>,
    );
    const app = captured as unknown as AppContextValue;
    expect(app.recall).toEqual({ mode: 'word-matching' });

    // Before the model is ready, a turn matches words and leaves no stored vector behind.
    await app.send('I am vegetarian.');
    const first = (await store.load()).messages.at(-1);
    expect(first?.inspection?.embedder).toBe(embedder.id);

    embedders.start();
    await tick();
    expect(embedders.state()).toEqual({ mode: 'meaning' });
    await app.send('I moved to Berlin last month.');
    const second = (await store.load()).messages.at(-1);
    expect(second?.inspection?.embedder).toBe('model-test');
    expect((await store.load()).memories.every((memory) => memory.embedding?.model === 'model-test')).toBe(
      true,
    );
  });
});

describe('two tabs of the same browser', () => {
  afterEach(() => vi.restoreAllMocks());

  /** Two tabs: each has its own copy of the data in memory, and both write to the same storage. */
  async function twoTabs(api: Partial<ApiClient>) {
    const store = new InMemoryStore();
    const data = initial();
    await store.replaceAll(data);
    const browser = sharedActivity();
    const client: ApiClient = {
      ...HAS_PASS,
      chat: async () => reply,
      extract: async () => [],
      health: async () => null,
      ...api,
    };
    const open = () => {
      const activity = browser.tab();
      let captured: AppContextValue | null = null;
      renderToString(
        <AppProvider
          services={{ store, api: client, embedders: createEmbedderSwitch(embedder, null), activity }}
          initialData={data}
        >
          <Grab
            onValue={(value) => {
              captured = value;
            }}
          />
        </AppProvider>,
      );
      return { app: captured as unknown as AppContextValue, activity };
    };
    return { store, first: open(), second: open() };
  }

  /** A model whose reply the test finishes by hand, and which remembers the signal it was given. */
  function heldReply() {
    let finish: (outcome: ChatOutcome) => void = () => {};
    const seen: { signal?: AbortSignal } = {};
    const chat: ApiClient['chat'] = (_messages, _onDelta, signal) => {
      if (signal) seen.signal = signal;
      return new Promise((resolve) => {
        finish = resolve;
      });
    };
    return { chat, seen, finish: (outcome: ChatOutcome = reply) => finish(outcome) };
  }

  const EMPTY = { profile: null, companions: [], messages: [], memories: [] };

  it('makes the tab that is used the one in use, and pauses the other', async () => {
    const { first, second } = await twoTabs({});
    await first.app.send('I live in Lisbon.');
    expect([first.activity.status(), second.activity.status()]).toEqual(['active', 'idle']);

    await second.app.forget('lisbon');
    expect([first.activity.status(), second.activity.status()]).toEqual(['elsewhere', 'active']);
  });

  it('changes nothing from a tab that has been paused', async () => {
    let calls = 0;
    const { store, first, second } = await twoTabs({
      chat: async () => {
        calls += 1;
        return reply;
      },
    });
    await first.app.send('I live in Lisbon.');
    await second.app.setTourStep(3);
    const before = await store.load();
    const callsBefore = calls;

    // Every action that writes, tried from the paused tab.
    await first.app.send('I moved to Berlin last month.');
    await first.app.forget('lisbon');
    await first.app.selectCompanion('kenji');
    await first.app.setTourStep(0);
    await first.app.importData(
      createExport({ profileName: 'Sam', companions: [], memories: [], messages: [], now: new Date(0) }),
    );
    await first.app.eraseEverything();

    expect(await store.load()).toEqual(before);
    expect(calls).toBe(callsBefore);
    expect(first.activity.status()).toBe('elsewhere');
  });

  it('ends a reply that is being written when another tab takes over: nothing more is sent or stored', async () => {
    const model = heldReply();
    let extractions = 0;
    const { store, first, second } = await twoTabs({
      chat: model.chat,
      extract: async () => {
        extractions += 1;
        return [];
      },
    });

    const replying = first.app.send('I moved from Lisbon to Berlin last month.');
    await tick();
    expect(model.seen.signal?.aborted).toBe(false);

    // The other tab is used: here, to erase everything.
    await second.app.eraseEverything();
    expect(await store.load()).toEqual(EMPTY);
    // The open request of the first tab was given up at that moment.
    expect(model.seen.signal?.aborted).toBe(true);

    // Even if the model's answer still arrives, it is not stored, and no memory extraction is asked for.
    model.finish();
    await replying;
    expect(await store.load()).toEqual(EMPTY);
    expect(extractions).toBe(0);
  });

  it('does not let a paused turn carry on when its tab is in use again', async () => {
    const model = heldReply();
    const { store, first, second } = await twoTabs({ chat: model.chat });

    const replying = first.app.send('I moved from Lisbon to Berlin last month.');
    await tick();
    await second.app.eraseEverything();
    // The other tab is closed before the first tab's reply has arrived, so the first is in use again.
    second.activity.close();
    expect(first.activity.status()).toBe('active');

    // The reply now arrives in a tab that is allowed to write. It still belongs to a turn that was
    // ended, worked out from data that has since been erased.
    model.finish();
    await replying;
    expect(await store.load()).toEqual(EMPTY);
  });

  it('keeps what the other tab did while a reply was being written here', async () => {
    const model = heldReply();
    const { store, first, second } = await twoTabs({ chat: model.chat });

    // This turn recalls the Lisbon memory and would save it again with its recall counted.
    const replying = first.app.send('What is the weather in Lisbon like?');
    await tick();
    await second.app.forget('lisbon');
    model.finish();
    await replying;

    expect((await store.load()).memories).toEqual([]);
  });

  it('lets the paused tab take over again when asked', async () => {
    const { first, second } = await twoTabs({});
    await first.app.send('I live in Lisbon.');
    await second.app.forget('lisbon');
    await first.app.takeOver();
    expect([first.activity.status(), second.activity.status()]).toEqual(['active', 'elsewhere']);
  });

  it('carries on in the paused tab when the other one is closed', async () => {
    const { store, first, second } = await twoTabs({});
    await first.app.send('I live in Lisbon.');
    await second.app.setTourStep(3);
    second.activity.close();
    expect(first.activity.status()).toBe('active');

    await first.app.forget('lisbon');
    expect((await store.load()).memories).toEqual([]);
  });

  it('does not report a turn that another tab cut short as a failure', async () => {
    const model = heldReply();
    const { first, second } = await twoTabs({ chat: model.chat });
    const replying = first.app.send('I moved to Berlin last month.');
    await tick();
    await second.app.forget('lisbon');
    model.finish();
    // Resolves, and without the notice a real failure would set (which would need a re-render to see,
    // so the check here is that nothing throws and the tab is simply paused).
    await expect(replying).resolves.toBeUndefined();
    expect(first.activity.status()).toBe('elsewhere');
  });
});

describe('the access form', () => {
  it('stops using the pass and erases this browser without waiting for the server', async () => {
    // A server that never answers: the erase must not wait on it.
    const deleteAccess = vi.fn(() => new Promise<never>(() => {}));
    const { app, store } = await setup(async () => reply, { deleteAccess });
    expect(await app.eraseEverything()).toBe(true);
    expect(deleteAccess).toHaveBeenCalledOnce();
    expect((await store.load()).profile).toBeNull();
    expect((await store.load()).memories).toEqual([]);
  });

  it('still stops using the pass when erasing this browser fails, and says it failed', async () => {
    const deleteAccess = vi.fn(async () => 'later' as const);
    const { app, store } = await setup(async () => reply, { deleteAccess });
    store.clear = async () => {
      throw new Error('storage refused');
    };
    expect(await app.eraseEverything()).toBe(false);
    expect(deleteAccess).toHaveBeenCalledOnce();
    expect((await store.load()).profile).not.toBeNull();
  });

  it('sends the form and deletes the answers through the API', async () => {
    const requestAccess = vi.fn(async () => ({ ok: true as const, messagesPerDay: 20 }));
    const deleteAccess = vi.fn(async () => 'later' as const);
    const { app } = await setup(async () => reply, { requestAccess, deleteAccess });
    const answers = { email: 'ada@example.org', heardFrom: 'A talk', wantsToTest: 'Recall' };
    expect(await app.requestAccess(answers)).toEqual({ ok: true, messagesPerDay: 20 });
    expect(requestAccess).toHaveBeenCalledWith(answers);
    expect(await app.deleteAccess()).toBe('later');
  });

  it('reports whether this browser holds a pass', async () => {
    expect((await setup(async () => reply)).app.hasPass).toBe(true);
    expect((await setup(async () => reply, { hasPass: () => false })).app.hasPass).toBe(false);
  });
});
