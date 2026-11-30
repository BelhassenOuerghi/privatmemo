import type { Conversation, Turn } from './locomo';

/**
 * How a turn is presented to a retrieval method. A question names a person, while the turn
 * that answers it is in the first person and does not, so who said a turn has to be part of
 * what is searched. The bare text is run as well, to show how much that matters for each method.
 */
export const VARIANTS = [
  { key: 'speaker', label: 'With the speaker', render: (turn: Turn) => `${turn.speaker}: ${turn.text}` },
  { key: 'text', label: 'Text only', render: (turn: Turn) => turn.text },
] as const;

export type Variant = (typeof VARIANTS)[number]['key'];

/** The presentation the results are reported for. It was chosen after the first results on this data. */
export const MAIN: Variant = 'speaker';

/** The conversation with every turn's text replaced by its presentation. */
export const presented = (conversation: Conversation, render: (turn: Turn) => string): Conversation => ({
  ...conversation,
  turns: conversation.turns.map((turn) => ({ ...turn, text: render(turn) })),
});
