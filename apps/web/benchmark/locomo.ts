/**
 * LoCoMo as this benchmark uses it: long two-person conversations, and questions that each
 * point at the turns holding their answer. Only the shape of the data is described here; the
 * data itself is downloaded by `pnpm fetch-benchmark-data` and is not part of this repository.
 */

export interface Turn {
  /** LoCoMo's own id, such as "D3:12": session 3, turn 12. */
  id: string;
  /** Position in the whole conversation, from 0. */
  index: number;
  session: number;
  speaker: string;
  /** What was said, with the caption of a shared picture appended when there is one. */
  text: string;
  /** When the session took place, in milliseconds. Null when the date could not be read. */
  time: number | null;
}

export const CATEGORIES = {
  1: 'Several turns needed',
  2: 'About time',
  3: 'Needs outside knowledge',
  4: 'One turn is enough',
  5: 'Trick question',
} as const;
export type Category = keyof typeof CATEGORIES;

export interface Question {
  id: string;
  conversation: string;
  text: string;
  category: Category;
  /** Ids of the turns that hold the answer. */
  evidence: string[];
}

export interface Conversation {
  id: string;
  turns: Turn[];
  questions: Question[];
}

export interface Loaded {
  conversations: Conversation[];
  /** Questions left out, by reason, so the report can say how many and why. */
  excluded: { noEvidence: number; unknownEvidence: number };
}

const MONTHS = [
  'january',
  'february',
  'march',
  'april',
  'may',
  'june',
  'july',
  'august',
  'september',
  'october',
  'november',
  'december',
];

/** Reads a LoCoMo session date such as "1:56 pm on 8 May, 2023". */
export function parseSessionTime(value: unknown): number | null {
  if (typeof value !== 'string') return null;
  const match = /^(\d{1,2}):(\d{2})\s*(am|pm)\s+on\s+(\d{1,2})\s+([A-Za-z]+),\s*(\d{4})$/i.exec(value.trim());
  if (!match) return null;
  const [, hour, minute, half, day, monthName, year] = match;
  const month = MONTHS.indexOf((monthName as string).toLowerCase());
  if (month === -1) return null;
  const hours = (Number(hour) % 12) + ((half as string).toLowerCase() === 'pm' ? 12 : 0);
  return Date.UTC(Number(year), month, Number(day), hours, Number(minute));
}

/** Evidence is written in several ways in the file: a list, a string that looks like one, "D1:3; D2:5". */
export function evidenceIds(value: unknown): string[] {
  const text = Array.isArray(value) ? value.join(' ') : typeof value === 'string' ? value : '';
  return [...new Set(text.match(/D\d+:\d+/g) ?? [])];
}

interface RawTurn {
  speaker?: unknown;
  dia_id?: unknown;
  text?: unknown;
  blip_caption?: unknown;
}

export function parseLocomo(raw: unknown): Loaded {
  if (!Array.isArray(raw)) throw new Error('LoCoMo: expected a list of conversations');
  const excluded = { noEvidence: 0, unknownEvidence: 0 };

  const conversations = raw.map((entry, position): Conversation => {
    const sample = entry as { sample_id?: unknown; conversation?: Record<string, unknown>; qa?: unknown[] };
    const id = typeof sample.sample_id === 'string' ? sample.sample_id : `conversation-${position + 1}`;
    const conversation = sample.conversation ?? {};

    const sessions = Object.keys(conversation)
      .map((key) => /^session_(\d+)$/.exec(key))
      .filter((match): match is RegExpExecArray => match !== null)
      .map((match) => Number(match[1]))
      .sort((a, b) => a - b);

    const turns: Turn[] = [];
    for (const session of sessions) {
      const time = parseSessionTime(conversation[`session_${session}_date_time`]);
      for (const turn of (conversation[`session_${session}`] as RawTurn[] | undefined) ?? []) {
        if (typeof turn.dia_id !== 'string' || typeof turn.text !== 'string') continue;
        const caption =
          typeof turn.blip_caption === 'string' ? ` [shares a picture: ${turn.blip_caption}]` : '';
        turns.push({
          id: turn.dia_id,
          index: turns.length,
          session,
          speaker: typeof turn.speaker === 'string' ? turn.speaker : '',
          text: `${turn.text}${caption}`,
          time,
        });
      }
    }

    const known = new Set(turns.map((turn) => turn.id));
    const questions: Question[] = [];
    (sample.qa ?? []).forEach((item, index) => {
      const qa = item as { question?: unknown; evidence?: unknown; category?: unknown };
      const evidence = evidenceIds(qa.evidence);
      const category = Number(qa.category);
      if (typeof qa.question !== 'string' || !(category in CATEGORIES)) return;
      if (evidence.length === 0) {
        excluded.noEvidence += 1;
        return;
      }
      if (evidence.some((turn) => !known.has(turn))) {
        excluded.unknownEvidence += 1;
        return;
      }
      questions.push({
        id: `${id}#${index + 1}`,
        conversation: id,
        text: qa.question,
        category: category as Category,
        evidence,
      });
    });
    return { id, turns, questions };
  });

  return { conversations, excluded };
}
