import type { ChatMessage, Memory, Persona } from './types';

/**
 * Rough token count (about four characters per token for English). Good enough
 * for showing the user what was sent; the provider's own usage numbers are used
 * when it returns them.
 */
export function estimateTokens(text: string): number {
  return Math.ceil(text.length / 4);
}

export interface PromptInput {
  persona: Persona;
  userName: string;
  /** Memories chosen for this reply, best first. */
  memories: readonly Pick<Memory, 'text' | 'type'>[];
  /** Earlier turns of this conversation, oldest first, without the new message. */
  history: readonly ChatMessage[];
  userMessage: string;
  /** How many earlier turns to include. */
  maxHistory?: number;
}

export interface PromptBreakdown {
  personaTokens: number;
  memoryTokens: number;
  memoryCount: number;
  historyTokens: number;
  historyCount: number;
  messageTokens: number;
  totalTokens: number;
}

export interface BuiltPrompt {
  messages: ChatMessage[];
  /** What was sent, by part. Shown in the Memory Inspector under "Sent to the model". */
  breakdown: PromptBreakdown;
}

export function buildPrompt(input: PromptInput): BuiltPrompt {
  const { persona, userName, memories, history, userMessage, maxHistory = 8 } = input;
  const name = userName.trim() || 'the user';

  const personaPart = [
    `You are ${persona.name}, ${persona.role}. ${persona.style}`,
    `You are talking with ${name}.`,
    'Reply in plain text, in at most 120 words.',
  ].join('\n');

  const memoryPart =
    memories.length === 0
      ? `You do not remember anything about ${name} yet. If asked what you know about them, say so.`
      : [
          `Things you remember about ${name} from earlier conversations:`,
          ...memories.map((memory) => `- ${memory.text} (${memory.type})`),
          'Use a memory only when it helps with the current message, and never invent one.',
        ].join('\n');

  // `slice(-0)` would return everything, so zero is handled explicitly.
  const recent = maxHistory > 0 ? history.slice(-maxHistory) : [];
  const messages: ChatMessage[] = [
    { role: 'system', content: `${personaPart}\n\n${memoryPart}` },
    ...recent,
    { role: 'user', content: userMessage },
  ];

  const personaTokens = estimateTokens(personaPart);
  const memoryTokens = estimateTokens(memoryPart);
  const historyTokens = recent.reduce((sum, message) => sum + estimateTokens(message.content), 0);
  const messageTokens = estimateTokens(userMessage);

  return {
    messages,
    breakdown: {
      personaTokens,
      memoryTokens,
      memoryCount: memories.length,
      historyTokens,
      historyCount: recent.length,
      messageTokens,
      totalTokens: personaTokens + memoryTokens + historyTokens + messageTokens,
    },
  };
}
