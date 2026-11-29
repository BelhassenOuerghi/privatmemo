/** The kinds of thing a companion can remember about the user. */
export const MEMORY_TYPES = ['fact', 'preference', 'event', 'goal'] as const;
export type MemoryType = (typeof MEMORY_TYPES)[number];

/** `replaced` memories are kept for the audit trail but never retrieved. */
export type MemoryStatus = 'active' | 'replaced';

export interface StoredEmbedding {
  /** Identifier of the embedder that produced the vector. Vectors from different models are not comparable. */
  model: string;
  vector: number[];
}

export interface Memory {
  id: string;
  /** A short statement about the user, written without "I": "Works as a data analyst". */
  text: string;
  type: MemoryType;
  /**
   * Slot name for things a person has only one of ("location", "occupation").
   * A new memory with the same attribute replaces the old one.
   */
  attribute?: string;
  /** 0..1. How much this should matter when deciding what to recall. */
  importance: number;
  createdAt: number;
  lastRecalledAt?: number;
  recallCount: number;
  status: MemoryStatus;
  /** Id of the memory that replaced this one. */
  replacedBy?: string;
  /** Which companion was being talked to when this was learned. */
  companionId: string;
  /** The user message this was learned from. */
  messageId?: string;
  embedding?: StoredEmbedding;
}

/** Output of an extractor, before it is reconciled with what is already known. */
export interface MemoryCandidate {
  text: string;
  type: MemoryType;
  importance: number;
  attribute?: string;
  /** Set by the LLM extractor when it judges that this contradicts a known memory. */
  replaces?: string;
}

export interface Persona {
  id: string;
  name: string;
  role: string;
  /** One or two sentences describing how the companion behaves. Sent with every reply. */
  style: string;
  /** Shown before the user has said anything. */
  greeting: string;
  /** True for the companions that ship with the app. */
  starter: boolean;
}

export type ChatRole = 'system' | 'user' | 'assistant';

export interface ChatMessage {
  role: ChatRole;
  content: string;
}
