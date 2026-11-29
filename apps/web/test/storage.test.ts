import 'fake-indexeddb/auto';
import { type Memory, STARTER_PERSONAS } from '@privatmemo/core';
import { deleteDB, openDB } from 'idb';
import { describe, expect, it } from 'vitest';
import { IdbStore } from '../src/storage/idbStore';
import {
  type AppData,
  type AppStore,
  InMemoryStore,
  type Profile,
  type StoredMessage,
} from '../src/storage/store';

const profile: Profile = { name: 'Alex', createdAt: 1, activeCompanionId: 'mira', tourStep: 1 };

const memory = (id: string, createdAt: number, text = `memory ${id}`): Memory => ({
  id,
  text,
  type: 'fact',
  importance: 0.5,
  createdAt,
  recallCount: 0,
  status: 'active',
  companionId: 'mira',
});

const message = (id: string, createdAt: number): StoredMessage => ({
  id,
  companionId: 'mira',
  role: 'user',
  text: `message ${id}`,
  createdAt,
});

// Both stores must behave the same: tests run against the in-memory one, the app against IndexedDB.
describe.each<[string, () => AppStore]>([
  ['InMemoryStore', () => new InMemoryStore()],
  ['IdbStore', () => new IdbStore()],
])('%s', (_name, create) => {
  it('starts empty', async () => {
    const store = create();
    await store.clear();
    expect(await store.load()).toEqual({ profile: null, companions: [], messages: [], memories: [] });
  });

  it('saves and loads everything, oldest first', async () => {
    const store = create();
    await store.clear();
    await store.saveProfile(profile);
    for (const persona of STARTER_PERSONAS) await store.saveCompanion(persona);
    await store.saveMessage(message('m2', 20));
    await store.saveMessage(message('m1', 10));
    await store.saveMemories([memory('b', 2), memory('a', 1)]);

    const data = await store.load();
    expect(data.profile).toEqual(profile);
    expect(data.companions.map((p) => p.id)).toEqual(['ada', 'kenji', 'mira']);
    expect(data.messages.map((m) => m.id)).toEqual(['m1', 'm2']);
    expect(data.memories.map((m) => m.id)).toEqual(['a', 'b']);
  });

  it('returns one fixed order, whatever order things were written in', async () => {
    const store = create();
    await store.clear();
    const custom = {
      ...(STARTER_PERSONAS[0] as (typeof STARTER_PERSONAS)[number]),
      id: 'custom-1',
      name: 'Aaron',
      starter: false,
    };
    await store.saveCompanion(custom);
    for (const persona of [...STARTER_PERSONAS].reverse()) await store.saveCompanion(persona);
    // Same timestamp on purpose: the tie must be broken the same way by both stores.
    await store.saveMemories([memory('b', 5), memory('a', 5), memory('c', 1)]);
    await store.saveMessage(message('y', 7));
    await store.saveMessage(message('x', 7));

    const data = await store.load();
    // Starters first, then by name: a custom companion called Aaron still comes after them.
    expect(data.companions.map((p) => p.id)).toEqual(['ada', 'kenji', 'mira', 'custom-1']);
    expect(data.memories.map((m) => m.id)).toEqual(['c', 'a', 'b']);
    expect(data.messages.map((m) => m.id)).toEqual(['x', 'y']);
  });

  it('updates a memory in place and deletes one', async () => {
    const store = create();
    await store.clear();
    await store.saveMemories([memory('a', 1), memory('b', 2)]);
    await store.saveMemories([{ ...memory('a', 1), recallCount: 3 }]);
    await store.deleteMemory('b');
    await store.saveMemories([]);

    const { memories } = await store.load();
    expect(memories).toHaveLength(1);
    expect(memories[0]?.recallCount).toBe(3);
  });

  it('replaces everything on import and clears on request', async () => {
    const store = create();
    await store.clear();
    await store.saveMemories([memory('old', 1)]);
    await store.saveMessage(message('old', 1));

    const imported: AppData = {
      profile: { ...profile, name: 'Sam' },
      companions: [...STARTER_PERSONAS].slice(0, 1),
      messages: [message('new', 5)],
      memories: [memory('new', 5)],
    };
    await store.replaceAll(imported);
    expect(await store.load()).toEqual(imported);

    await store.clear();
    expect((await store.load()).profile).toBeNull();
    expect((await store.load()).memories).toEqual([]);
  });

  it('hands out copies, so callers cannot change stored data by accident', async () => {
    const store = create();
    await store.clear();
    const original = memory('a', 1);
    await store.saveMemories([original]);
    original.text = 'changed after saving';
    const first = (await store.load()).memories[0];
    if (first) first.text = 'changed after loading';
    expect((await store.load()).memories[0]?.text).toBe('memory a');
  });
});

describe('IdbStore', () => {
  it('works again after an open that failed', async () => {
    // A database left behind by a newer version of the app makes the open fail.
    const name = 'privatmemo-newer-version';
    const newer = await openDB(name, 99, { upgrade() {} });
    newer.close();
    const store = new IdbStore(name);
    await expect(store.load()).rejects.toThrow();

    await deleteDB(name);
    expect((await store.load()).profile).toBeNull();
  });
});
