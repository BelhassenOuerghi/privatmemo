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
  /** The answer the dataset gives, as text. Empty when it gives none. */
  answer: string;
}

export interface Conversation {
  id: string;
  turns: Turn[];
  questions: Question[];
  /**
   * The dataset's own observations: short statements about each speaker, written by a language
   * model session by session, each naming the turn it was taken from. They are what an extractor
   * made of the conversation, and so the nearest thing in the dataset to the memories the app
   * stores.
   */
  statements: Statement[];
  /**
   * Ids of the turns that a statement cites, in the order of the conversation. A turn that is
   * cited is one an extractor found something worth keeping in.
   */
  observed: string[];
}

export interface Statement {
  /** Made here, unique within the conversation: the session and the statement's place, such as "S3:41". */
  id: string;
  /** Position among the statements of the conversation, from 0. */
  index: number;
  session: number;
  /** Who the statement is about. */
  speaker: string;
  text: string;
  /** When the session it was written about took place, in milliseconds. Null when the date could not be read. */
  time: number | null;
  /** Ids of the turns it was taken from, as far as the conversation has them. */
  turns: string[];
}

export interface Loaded {
  conversations: Conversation[];
  /** Questions left out, by reason, so the report can say how many and why. */
  excluded: { noEvidence: number; unknownEvidence: number; malformedEvidence: number };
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
  if (Number(hour) < 1 || Number(hour) > 12 || Number(minute) > 59) return null;
  const hours = (Number(hour) % 12) + ((half as string).toLowerCase() === 'pm' ? 12 : 0);
  const time = Date.UTC(Number(year), month, Number(day), hours, Number(minute));
  // A day the month does not have (31 April, 32 May) would silently become a day of the next month.
  return new Date(time).getUTCDate() === Number(day) ? time : null;
}

export interface Evidence {
  /** Turn ids in the form the conversation uses, such as "D3:12". */
  ids: string[];
  /** True when an entry could not be read as a turn id at all. */
  malformed: boolean;
}

/**
 * Reads the evidence of a question. The file writes it in several ways: a list of ids, a
 * string that looks like a list, several ids in one string, and now and then an id with a
 * stray colon ("D:11:26") or a leading zero ("D30:05"). The last two are put right. Anything
 * else that is not an id marks the evidence as malformed, so the question can be left out
 * instead of being scored against part of its evidence.
 */
export function readEvidence(value: unknown): Evidence {
  const text = Array.isArray(value) ? value.join(' ') : typeof value === 'string' ? value : '';
  const ids = new Set<string>();
  let malformed = false;
  for (const entry of text.split(/[\s,;'"[\]]+/).filter(Boolean)) {
    const match = /^D:?(\d+):(\d+)$/.exec(entry);
    if (match) ids.add(`D${Number(match[1])}:${Number(match[2])}`);
    else malformed = true;
  }
  return { ids: [...ids], malformed };
}

/**
 * The observations of one conversation, as statements. They are filed by session and then by
 * speaker, each as a sentence and the turn or turns it was taken from. A citation of a turn the
 * conversation does not have is dropped; the statement is kept, since it is still something a
 * search over statements can return.
 */
function readStatements(
  observation: unknown,
  turns: readonly Turn[],
  timeOf: (session: number) => number | null,
): Statement[] {
  const known = new Set(turns.map((turn) => turn.id));
  const record = (value: unknown): Record<string, unknown> =>
    value !== null && typeof value === 'object' && !Array.isArray(value)
      ? (value as Record<string, unknown>)
      : {};
  const sessions = Object.keys(record(observation))
    .map((key) => /^session_(\d+)_observation$/.exec(key))
    .filter((match): match is RegExpExecArray => match !== null)
    .map((match) => Number(match[1]))
    .sort((a, b) => a - b);

  const statements: Statement[] = [];
  for (const session of sessions) {
    const bySpeaker = record(record(observation)[`session_${session}_observation`]);
    for (const [speaker, entries] of Object.entries(bySpeaker)) {
      if (!Array.isArray(entries)) continue;
      for (const entry of entries) {
        if (!Array.isArray(entry) || typeof entry[0] !== 'string') continue;
        statements.push({
          id: `S${session}:${statements.length + 1}`,
          index: statements.length,
          session,
          speaker,
          text: entry[0],
          time: timeOf(session),
          turns: readEvidence(entry[1]).ids.filter((id) => known.has(id)),
        });
      }
    }
  }
  return statements;
}

interface RawTurn {
  speaker?: unknown;
  dia_id?: unknown;
  text?: unknown;
  blip_caption?: unknown;
}

export function parseLocomo(raw: unknown): Loaded {
  if (!Array.isArray(raw)) throw new Error('LoCoMo: expected a list of conversations');
  const excluded = { noEvidence: 0, unknownEvidence: 0, malformedEvidence: 0 };

  const conversations = raw.map((entry, position): Conversation => {
    const sample = entry as {
      sample_id?: unknown;
      conversation?: Record<string, unknown>;
      qa?: unknown[];
      observation?: unknown;
    };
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
      const qa = item as { question?: unknown; evidence?: unknown; category?: unknown; answer?: unknown };
      const { ids: evidence, malformed } = readEvidence(qa.evidence);
      const category = Number(qa.category);
      if (typeof qa.question !== 'string' || !(category in CATEGORIES)) return;
      if (malformed) {
        excluded.malformedEvidence += 1;
        return;
      }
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
        answer: typeof qa.answer === 'string' || typeof qa.answer === 'number' ? String(qa.answer) : '',
      });
    });
    const statements = readStatements(sample.observation, turns, (session) =>
      parseSessionTime(conversation[`session_${session}_date_time`]),
    );
    const cited = new Set(statements.flatMap((statement) => statement.turns));
    const observed = turns.filter((turn) => cited.has(turn.id)).map((turn) => turn.id);
    return { id, turns, questions, statements, observed };
  });

  return { conversations, excluded };
}
