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
}

/** Everything the Memory Inspector shows for one reply. */
export interface Inspection {
  used: UsedMemory[];
  saved: SavedMemory[];
  /** What was sent to the model, by part. Null when nothing was sent. */
  sent: PromptBreakdown | null;
  trace: Trace;
  /** How memories were extracted from the user's message. */
  extraction: 'model' | 'rules' | 'skipped';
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

export class InMemoryStore implements AppStore {
  private profile: Profile | null = null;
  private companions = new Map<string, Persona>();
  private messages = new Map<string, StoredMessage>();
  private memories = new Map<string, Memory>();

  async load(): Promise<AppData> {
    return clone({
      profile: this.profile,
      companions: [...this.companions.values()],
      messages: [...this.messages.values()].sort((a, b) => a.createdAt - b.createdAt),
      memories: [...this.memories.values()].sort((a, b) => a.createdAt - b.createdAt),
    });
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
