import type { Memory, MemoryType, Persona, PromptBreakdown } from '@privatmemo/core';

export interface Profile {
  name: string;
  createdAt: number;
  activeCompanionId: string;
  /** Current step of the guided tour. 0 means the tour is finished or was skipped. */
  tourStep: number;
}

/** A memory as it was when a reply used it. Kept as a snapshot so the record survives later edits. */
export interface UsedMemory {
  memoryId: string;
  text: string;
  type: MemoryType;
  relevance: number;
  recency: number;
  importance: number;
  score: number;
}

export interface SavedMemory {
  memoryId: string;
  text: string;
  type: MemoryType;
  change: 'new' | 'replaced' | 'reinforced';
  /** For `replaced`: the text of the memory that was superseded. */
  replacedText?: string;
}

export interface Trace {
  /** `scripted` when no model wrote the reply. */
  provider: string;
  providerLabel: string;
  model?: string;
  latencyMs: number;
  promptTokens: number;
  completionTokens: number;
  /** True when the token counts are the app's estimate, not the provider's own numbers. */
  tokensEstimated: boolean;
  /** True when the reply was cut off: the model stopped early or the connection went quiet. */
  truncated: boolean;
}

/** Everything the Memory Inspector shows for one reply. */
export interface Inspection {
  used: UsedMemory[];
  saved: SavedMemory[];
  /** The prompt that left the browser, by part. Null only when the request never left (offline). */
  sent: PromptBreakdown | null;
  /**
   * `answered`: a model wrote the reply. `no-reply`: the prompt was sent but no model answered.
   * `not-sent`: it never left, because the server could not be reached. `no-pass`: it never left,
   * because this browser had no access pass.
   */
  delivery: 'answered' | 'no-reply' | 'not-sent' | 'no-pass';
  /**
   * The second request, for memory extraction: the message, and the stored memories sent with it.
   * `tokens` is the estimated size of both together. Null when no such request is made. It is
   * written before the request goes out, so it can name a request that was never completed.
   */
  extractionRequest: { known: { memoryId: string; text: string }[]; tokens: number } | null;
  trace: Trace;
  /** How memories were extracted from the user's message. */
  /** How memories were extracted. `pending` is only seen if the turn was interrupted before learning finished. */
  extraction: 'model' | 'rules' | 'skipped' | 'pending';
  /** Which embedder ranked the memories. */
  embedder: string;
}

export interface StoredMessage {
  id: string;
  companionId: string;
  role: 'user' | 'assistant';
  text: string;
  createdAt: number;
  inspection?: Inspection;
}

export interface AppData {
  profile: Profile | null;
  companions: Persona[];
  messages: StoredMessage[];
  memories: Memory[];
}

/**
 * Where the user's data lives. The app uses IndexedDB in the browser; tests
 * use `InMemoryStore`. Nothing behind this interface ever talks to a server.
 */
export interface AppStore {
  load(): Promise<AppData>;
  saveProfile(profile: Profile): Promise<void>;
  saveCompanion(companion: Persona): Promise<void>;
  saveMessage(message: StoredMessage): Promise<void>;
  /** Inserts or updates the given memories. */
  saveMemories(memories: readonly Memory[]): Promise<void>;
  deleteMemory(id: string): Promise<void>;
  /** Replaces everything, used when importing an export file. */
  replaceAll(data: AppData): Promise<void>;
  clear(): Promise<void>;
}

const clone = <T>(value: T): T => structuredClone(value);

const byTimeThenId = <T extends { createdAt: number; id: string }>(a: T, b: T) =>
  a.createdAt - b.createdAt || a.id.localeCompare(b.id);

/**
 * Puts loaded data in one fixed order, whatever order the backend returned it in:
 * messages and memories oldest first (ties broken by id), companions with the
 * starters first and then by name. Every store returns its data through this,
 * so the app looks the same after a reload and tests on one store hold for the other.
 */
export function orderData(data: AppData): AppData {
  return {
    profile: data.profile,
    companions: [...data.companions].sort(
      (a, b) =>
        Number(b.starter) - Number(a.starter) || a.name.localeCompare(b.name) || a.id.localeCompare(b.id),
    ),
    messages: [...data.messages].sort(byTimeThenId),
    memories: [...data.memories].sort(byTimeThenId),
  };
}

export class InMemoryStore implements AppStore {
  private profile: Profile | null = null;
  private companions = new Map<string, Persona>();
  private messages = new Map<string, StoredMessage>();
  private memories = new Map<string, Memory>();

  async load(): Promise<AppData> {
    return clone(
      orderData({
        profile: this.profile,
        companions: [...this.companions.values()],
        messages: [...this.messages.values()],
        memories: [...this.memories.values()],
      }),
    );
  }

  async saveProfile(profile: Profile): Promise<void> {
    this.profile = clone(profile);
  }

  async saveCompanion(companion: Persona): Promise<void> {
    this.companions.set(companion.id, clone(companion));
  }

  async saveMessage(message: StoredMessage): Promise<void> {
    this.messages.set(message.id, clone(message));
  }

  async saveMemories(memories: readonly Memory[]): Promise<void> {
    for (const memory of memories) this.memories.set(memory.id, clone(memory));
  }

  async deleteMemory(id: string): Promise<void> {
    this.memories.delete(id);
  }

  async replaceAll(data: AppData): Promise<void> {
    await this.clear();
    this.profile = clone(data.profile);
    for (const companion of data.companions) this.companions.set(companion.id, clone(companion));
    for (const message of data.messages) this.messages.set(message.id, clone(message));
    for (const memory of data.memories) this.memories.set(memory.id, clone(memory));
  }

  async clear(): Promise<void> {
    this.profile = null;
    this.companions.clear();
    this.messages.clear();
    this.memories.clear();
  }
}
