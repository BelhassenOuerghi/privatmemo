import { createExport, HashingEmbedder, type Memory, STARTER_PERSONAS } from '@privatmemo/core';
import { renderToString } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import type { ApiClient, ChatOutcome } from '../src/lib/api';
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
    <AppProvider services={{ store, api, embedder }} initialData={data}>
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
