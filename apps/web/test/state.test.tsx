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
import type { ApiClient, ChatOutcome } from '../src/lib/api';
import { monotonicClock } from '../src/lib/clock';
import { sharedCoordination } from '../src/lib/coordination';
import { type AppContextValue, AppProvider, useApp } from '../src/state';
import { type AppData, InMemoryStore } from '../src/storage/store';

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
async function setup(chat: ApiClient['chat']) {
  const store = new InMemoryStore();
  const data = initial();
  await store.replaceAll(data);
  const api: ApiClient = { chat, extract: async () => [], health: async () => null };
  let captured: AppContextValue | null = null;
  renderToString(
    <AppProvider
      services={{
        store,
        api,
        embedders: createEmbedderSwitch(embedder, null),
        coordination: sharedCoordination().tab(),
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
    const api: ApiClient = { chat: async () => reply, extract: async () => [], health: async () => null };
    let captured: AppContextValue | null = null;
    renderToString(
      <AppProvider
        services={{ store, api, embedders, coordination: sharedCoordination().tab() }}
        initialData={data}
      >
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
  /** Two tabs: each has its own copy of the data in memory, and both write to the same storage. */
  async function twoTabs(chat: ApiClient['chat']) {
    const store = new InMemoryStore();
    const data = initial();
    await store.replaceAll(data);
    const browser = sharedCoordination();
    const api: ApiClient = { chat, extract: async () => [], health: async () => null };
    const open = () => {
      let captured: AppContextValue | null = null;
      renderToString(
        <AppProvider
          services={{
            store,
            api,
            embedders: createEmbedderSwitch(embedder, null),
            coordination: browser.tab(),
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
      return captured as unknown as AppContextValue;
    };
    return { store, first: open(), second: open() };
  }

  it('does not let a reply in one tab put back what the other tab erased meanwhile', async () => {
    let finish: (outcome: ChatOutcome) => void = () => {};
    const { store, first, second } = await twoTabs(
      () =>
        new Promise((resolve) => {
          finish = resolve;
        }),
    );

    const replying = first.send('Do I still live in Lisbon?');
    await tick();
    // The other tab erases everything while that reply is still being written.
    const erasing = second.eraseEverything();
    await tick();
    finish(reply);
    await Promise.all([replying, erasing]);

    expect(await store.load()).toEqual({ profile: null, companions: [], messages: [], memories: [] });
  });

  it('does not bring back a memory that the other tab has forgotten', async () => {
    const { store, first, second } = await twoTabs(async () => reply);
    await second.forget('lisbon');
    // This tab has not been told yet and still shows the memory. Its next turn must not save it again.
    await first.send('What is the weather in Lisbon like?');

    const stored = await store.load();
    expect(stored.memories.map((memory) => memory.id)).not.toContain('lisbon');
    expect(stored.messages.at(-1)?.inspection?.used).toEqual([]);
  });

  it('sends nothing when the other tab has erased everything in the meantime', async () => {
    let calls = 0;
    const { store, first, second } = await twoTabs(async () => {
      calls += 1;
      return reply;
    });
    await second.eraseEverything();
    await first.send('Hello again, it is me.');
    expect(calls).toBe(0);
    expect((await store.load()).messages).toEqual([]);
  });

  it('keeps messages from both tabs in the order they were written, even if the clock stands still', async () => {
    vi.spyOn(Date, 'now').mockReturnValue(1_800_000_000_000);
    const { store, first, second } = await twoTabs(async () => reply);
    await first.send('I live in Lisbon.');
    await second.send('I moved to Berlin last month.');
    await first.send('And I am vegetarian.');

    const stored = (await store.load()).messages;
    expect(stored.map((message) => message.text).filter((text) => text !== 'Noted.')).toEqual([
      'I live in Lisbon.',
      'I moved to Berlin last month.',
      'And I am vegetarian.',
    ]);
    const stamps = stored.map((message) => message.createdAt);
    expect(new Set(stamps).size).toBe(stamps.length);
  });
});
