import type { Memory, Persona } from '@privatmemo/core';
import { type DBSchema, type IDBPDatabase, openDB } from 'idb';
import { type AppData, type AppStore, orderData, type Profile, type StoredMessage } from './store';

interface Schema extends DBSchema {
  profile: { key: string; value: Profile };
  companions: { key: string; value: Persona };
  messages: { key: string; value: StoredMessage; indexes: { byCompanion: string } };
  memories: { key: string; value: Memory };
}

const DB_NAME = 'privatmemo';
const DB_VERSION = 1;
const PROFILE_KEY = 'me';
const STORES = ['profile', 'companions', 'messages', 'memories'] as const;

/** The user's data, kept in the browser's IndexedDB. It never leaves the device through this class. */
export class IdbStore implements AppStore {
  private db: Promise<IDBPDatabase<Schema>> | null = null;
  private readonly name: string;

  constructor(name: string = DB_NAME) {
    this.name = name;
  }

  private open(): Promise<IDBPDatabase<Schema>> {
    if (!this.db) {
      const opening = openDB<Schema>(this.name, DB_VERSION, {
        upgrade(db) {
          db.createObjectStore('profile');
          db.createObjectStore('companions', { keyPath: 'id' });
          db.createObjectStore('messages', { keyPath: 'id' }).createIndex('byCompanion', 'companionId');
          db.createObjectStore('memories', { keyPath: 'id' });
        },
      });
      // A failed open must not be remembered, or the store would stay broken after the cause is gone.
      opening.catch(() => {
        if (this.db === opening) this.db = null;
      });
      this.db = opening;
    }
    return this.db;
  }

  async load(): Promise<AppData> {
    const db = await this.open();
    const [profile, companions, messages, memories] = await Promise.all([
      db.get('profile', PROFILE_KEY),
      db.getAll('companions'),
      db.getAll('messages'),
      db.getAll('memories'),
    ]);
    return orderData({ profile: profile ?? null, companions, messages, memories });
  }

  async saveProfile(profile: Profile): Promise<void> {
    await (await this.open()).put('profile', profile, PROFILE_KEY);
  }

  async saveCompanion(companion: Persona): Promise<void> {
    await (await this.open()).put('companions', companion);
  }

  async saveMessage(message: StoredMessage): Promise<void> {
    await (await this.open()).put('messages', message);
  }

  async saveMemories(memories: readonly Memory[]): Promise<void> {
    if (memories.length === 0) return;
    const tx = (await this.open()).transaction('memories', 'readwrite');
    await Promise.all([...memories.map((memory) => tx.store.put(memory)), tx.done]);
  }

  async deleteMemory(id: string): Promise<void> {
    await (await this.open()).delete('memories', id);
  }

  async replaceAll(data: AppData): Promise<void> {
    // One transaction, so a failed import leaves the previous data intact.
    const tx = (await this.open()).transaction(STORES, 'readwrite');
    const work: Promise<unknown>[] = STORES.map((name) => tx.objectStore(name).clear());
    if (data.profile) work.push(tx.objectStore('profile').put(data.profile, PROFILE_KEY));
    for (const companion of data.companions) work.push(tx.objectStore('companions').put(companion));
    for (const message of data.messages) work.push(tx.objectStore('messages').put(message));
    for (const memory of data.memories) work.push(tx.objectStore('memories').put(memory));
    await Promise.all([...work, tx.done]);
  }

  async clear(): Promise<void> {
    const tx = (await this.open()).transaction(STORES, 'readwrite');
    await Promise.all([...STORES.map((name) => tx.objectStore(name).clear()), tx.done]);
  }
}
