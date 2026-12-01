/**
 * Scripted replies for when no language model can be reached (none configured,
 * the daily budget is used up, or the visitor is offline). The memory system
 * still runs for real in this mode; only the wording of the reply is canned,
 * and the reply says so.
 */
export interface DemoReplyInput {
  userName: string;
  /** Text of the memories saved from the user's message. */
  saved: readonly string[];
  /** Text of the memories retrieved for the user's message. */
  used: readonly string[];
}

function lowerFirst(text: string): string {
  return text.charAt(0).toLowerCase() + text.slice(1);
}

function joinList(items: readonly string[]): string {
  const parts = items.map(lowerFirst);
  if (parts.length <= 1) return parts[0] ?? '';
  return `${parts.slice(0, -1).join('; ')}; and ${parts[parts.length - 1]}`;
}

/**
 * Said at the end of every scripted reply. It gives no reason, because the reasons differ and only the
 * Inspector knows which one applies: no pass yet, nothing configured, a server out of reach, or a
 * provider that received the prompt and did not answer.
 */
export const DEMO_NOTICE = 'This is a scripted reply, written on this device, not by a language model.';

export function demoReply({ userName, saved, used }: DemoReplyInput): string {
  const name = userName.trim();
  const sentences: string[] = [];

  if (saved.length > 0) {
    const count = saved.length === 1 ? 'one thing' : `${saved.length} things`;
    sentences.push(`Noted${name ? `, ${name}` : ''}. I have kept ${count}: ${joinList(saved)}.`);
  }
  if (used.length > 0) {
    sentences.push(`From what I already remember, this looked relevant: ${joinList(used)}.`);
  }
  if (sentences.length === 0) {
    sentences.push(
      'I found nothing in that message to remember, and nothing relevant in what I already know. Tell me something about yourself and watch the Memory Inspector.',
    );
  }
  sentences.push(DEMO_NOTICE);
  return sentences.join(' ');
}
