/**
 * Rule-based memory extraction.
 *
 * This is the baseline extractor: a fixed set of patterns for first-person
 * statements. It runs instantly on the device, needs no model, and is what the
 * app falls back to when no language model is reachable. It is deliberately
 * narrow (English only, common phrasings only) and deliberately cautious: when
 * a sentence is ambiguous it keeps nothing, because a wrong memory is worse
 * than a missing one. The roadmap replaces the `salience` gate with a trained
 * classifier and measures both against the LLM extractor on a benchmark.
 */
import { clamp01 } from './scoring';
import type { MemoryCandidate, MemoryType } from './types';

const MONTHS = 'january|february|march|april|may|june|july|august|september|october|november|december';
const DAYS = 'monday|tuesday|wednesday|thursday|friday|saturday|sunday';
const COUNT = '\\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|a few|a couple of';

/** Matches phrases that pin something to a point in time: "next Thursday", "in two weeks", "in March". */
export const TIME_EXPRESSION = new RegExp(
  `\\b(?:today|tonight|tomorrow|yesterday|(?:next|this|last) (?:week|weekend|month|year|${DAYS})|on (?:${DAYS})|in (?:${COUNT}) (?:day|week|month|year)s?|in (?:${MONTHS})|(?:${MONTHS}) \\d{1,2}|\\d{1,2}(?:st|nd|rd|th)? (?:of )?(?:${MONTHS}))\\b`,
  'i',
);

/** Longer messages are cut before extraction, so the work done on untrusted text is bounded. */
export const MAX_EXTRACTION_CHARS = 4000;

const FILLERS =
  /^(?:(?:well|actually|also|btw|by the way|yes please|yes|yeah|yep|no|nope|ok|okay|so|and|but|oh|hi|hello|hey|thanks|thank you|please|sure|great|good news)\b[,!.\s]*)+/i;

const CLAUSE_BREAK =
  /(?:\s*[,;]\s*(?:(?:and|but|so|also|plus)\s+)?|\s+(?:and|but|so|also|plus)\s+)(?=(?:i|i'm|i've|i'd|my)\b)/i;

/** Whitespace after a sentence end, unless the full stop belongs to a short abbreviation ("St. Louis"). */
const SENTENCE_BREAK = /(?<=[.!?])(?<!\b(?:St|Dr|Mr|Mrs|Ms|Prof|Mt|Jr|Sr|vs|etc)\.)\s+/;

const JOB_NOUNS =
  'engineer|developer|analyst|scientist|designer|manager|teacher|nurse|doctor|student|researcher|lawyer|writer|consultant|architect|accountant|founder|chef|driver|pilot|professor|lecturer|technician|specialist|officer|assistant|director|programmer|editor|journalist|therapist|pharmacist|electrician|mechanic';

/** A job title: at most two plain modifiers, then the job word as the last word ("senior data analyst"). */
const JOB_TITLE = new RegExp(`^(?:[\\p{L}-]+\\s){0,2}(?:${JOB_NOUNS})$`, 'iu');

/** Words that make "I'm a ... driver" a description or a side activity, not the person's occupation. */
const NOT_AN_OCCUPATION =
  /\b(?:nervous|good|bad|terrible|careful|slow|fast|keen|avid|great|decent|lousy|part-time|occasional|amateur|hobby|weekend|volunteer|former|aspiring|future)\b/i;

const MILESTONE_WORDS =
  /\b(?:interview|offer|job|promotion|place|scholarship|grant|result|diagnosis|visa|ticket|flight|contract|degree|certificate|licen[cs]e|raise|award)s?\b/i;

const APPOINTMENT_WORDS =
  /\b(?:interview|exam|meeting|appointment|deadline|presentation|test|wedding|surgery|trip|flight|audition|review)s?\b/i;

const FAMILY_WORDS =
  /\b(?:dog|cat|kid|kids|child|children|son|daughter|brother|sister|wife|husband|partner|baby|twins)\b/i;

const RELATION_WORDS =
  /^(?:wife|husband|partner|son|daughter|dog|cat|boss|manager|sister|brother|mother|father|mum|mom|dad|best friend)(?:'s name)?$/i;

const IRREGULAR_VERBS: Record<string, string> = {
  have: 'has',
  do: 'does',
  go: 'goes',
  am: 'is',
  are: 'is',
};

/** Words that can follow a frequency adverb but are not a present-tense verb that can be conjugated. */
const NOT_A_BASE_VERB = new Set([
  ...'was were had did been got went came saw took made said thought knew felt found gave told became left kept began wrote ran ate slept spoke chose drove met paid sent spent stood understood won lost'.split(
    ' ',
  ),
  ...'really just even quite ever also still almost already'.split(' '),
  ...'can could will would should must might may shall am is are'.split(' '),
]);

/** Base verbs that happen to end in "ed". */
const BASE_VERBS_IN_ED = new Set([
  'need',
  'feed',
  'speed',
  'bleed',
  'breed',
  'heed',
  'exceed',
  'succeed',
  'proceed',
]);

const TRAILING_PUNCTUATION = new Set(['.', '!', ',', ';', ':', ' ', '\t', '\n', '\r']);

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/**
 * Removes trailing punctuation and whitespace. A backwards scan instead of
 * `/[.!,;:\s]+$/`, which is quadratic on a long run of punctuation that is not
 * at the end of the string.
 */
function trimTrailing(text: string): string {
  let end = text.length;
  while (end > 0 && TRAILING_PUNCTUATION.has(text.charAt(end - 1))) end--;
  return text.slice(0, end);
}

/** "ramble" becomes "rambles", "study" becomes "studies", "mix up" becomes "mixes up". */
export function thirdPerson(verbPhrase: string): string {
  const [first = '', ...rest] = verbPhrase.trim().split(/\s+/);
  const verb = first.toLowerCase();
  let out: string;
  if (IRREGULAR_VERBS[verb]) out = IRREGULAR_VERBS[verb];
  else if (/(?:s|sh|ch|x|z|o)$/.test(verb)) out = `${verb}es`;
  else if (/[^aeiou]y$/.test(verb)) out = `${verb.slice(0, -1)}ies`;
  else out = `${verb}s`;
  return [out, ...rest].join(' ');
}

function isBaseVerb(word: string): boolean {
  if (!/^[a-z]+$/.test(word) || NOT_A_BASE_VERB.has(word)) return false;
  if (word.endsWith('ly')) return false;
  return !word.endsWith('ed') || BASE_VERBS_IN_ED.has(word);
}

/** Rewrites what is left of a first-person clause so it reads as a statement about someone else. */
function swapPronouns(text: string): string {
  return (
    text
      .replace(/\bi was\b/gi, 'they were')
      .replace(/\bi wasn't\b/gi, "they weren't")
      .replace(/\bi'm\b/gi, "they're")
      .replace(/\bi am\b/gi, 'they are')
      .replace(/\bi've\b/gi, "they've")
      .replace(/\bi'd\b/gi, "they'd")
      .replace(/\bi'll\b/gi, "they'll")
      .replace(/\bmyself\b/gi, 'themselves')
      .replace(/\bmine\b/gi, 'theirs')
      .replace(/\bmy\b/gi, 'their')
      .replace(/\bme\b/gi, 'them')
      // A capital "I" straight after a capitalised word is part of a name ("World War I"), not the pronoun.
      .replace(/(?<!\p{Lu}\p{L}*\s)\bI\b/gu, 'they')
      .replace(/\bi\b/g, 'they')
  );
}

function tidy(text: string, verbatim: boolean): string {
  const rewritten = verbatim ? text : swapPronouns(text);
  return trimTrailing(
    rewritten.replace(/\s*,\s*(?:so|which|but|because|though|although)\b.*$/i, '').replace(/\s+/g, ' '),
  ).trim();
}

function candidate(
  text: string,
  type: MemoryType,
  importance: number,
  attribute?: string,
  options: { verbatim?: boolean } = {},
): MemoryCandidate | null {
  const cleaned = tidy(text, options.verbatim ?? false);
  if (cleaned.length < 4 || cleaned.length > 200) return null;
  const result: MemoryCandidate = { text: capitalize(cleaned), type, importance: clamp01(importance) };
  if (attribute) result.attribute = attribute;
  return result;
}

/**
 * The proper-noun phrase a value starts with: "New York in March" gives
 * "New York", "the Netherlands" stays whole, "a new team at work" gives null.
 * Slots such as location are only filled from a named value, which keeps
 * idioms ("I work at night") from overwriting real facts.
 */
function properNoun(value: string): string | null {
  const match = value.match(
    /^(?:the\s+)?\p{Lu}[\p{L}\p{N}.'-]*(?:\s+(?:\p{Lu}[\p{L}\p{N}.'-]*|(?:de|del|la|le|of|the|upon|am)(?=\s+\p{Lu})))*/u,
  );
  return match ? trimTrailing(match[0]) : null;
}

function isJobTitle(value: string): boolean {
  const title = value.replace(/^an?\s+/i, '');
  return JOB_TITLE.test(title) && !NOT_AN_OCCUPATION.test(title);
}

/** True when what follows the verb is a bare pronoun, is addressed to the assistant, or is only about right now. */
function isSmallTalk(object: string): boolean {
  const text = object.trim();
  return (
    /^(?:it|this|that|these|those|them|him|her|one|so|too)\b/i.test(text) ||
    /\b(?:you|your|yours)\b/i.test(text) ||
    /\b(?:now|for a (?:second|minute|moment|bit))$/i.test(text)
  );
}

function livesIn(value: string): MemoryCandidate | null {
  const place = properNoun(value);
  // Only a named place fills the location slot. "I live in a small village" is kept as a plain fact.
  return place
    ? candidate(`Lives in ${place}`, 'fact', 0.66, 'location', { verbatim: true })
    : candidate(`Lives in ${value}`, 'fact', 0.5);
}

interface Rule {
  pattern: RegExp;
  /** Return null to let later rules try the clause. */
  build: (match: RegExpMatchArray, clause: string) => MemoryCandidate | null;
}

const hasTime = (clause: string) => TIME_EXPRESSION.test(clause);

const RULES: Rule[] = [
  {
    pattern: /^(?:my name is|i am called|i'm called|(?:please )?call me)\s+(.+)$/i,
    build: (m) => {
      const value = m[1] ?? '';
      // A name is one to three capitalised words and nothing else, so "call me crazy",
      // "call me back later" and "my name is not important" are not names.
      if (!/^\p{Lu}[\p{L}'-]*(?:\s+\p{Lu}[\p{L}'-]*){0,2}$/u.test(value)) return null;
      return candidate(`Name is ${value}`, 'fact', 0.8, 'name', { verbatim: true });
    },
  },
  {
    pattern: /^i(?:'m| am) (allergic to .+)$/i,
    build: (m) => candidate(`Is ${m[1]}`, 'fact', 0.85),
  },
  {
    pattern: /^i(?:'m| am) (\d{1,3})(?: years old)?$/i,
    build: (m) => candidate(`Is ${m[1]} years old`, 'fact', 0.5, 'age'),
  },
  {
    pattern: /^i(?: currently| now| still)? live(?: now)? in (.+)$/i,
    build: (m) => livesIn(m[1] ?? ''),
  },
  {
    pattern: /^i(?:'m| am)(?: currently| now)? (?:living|based) in (.+)$/i,
    build: (m) => livesIn(m[1] ?? ''),
  },
  {
    pattern: /^i(?:'ve| have)?(?: just| recently)? moved to (.+)$/i,
    build: (m) => {
      // "Moved to a new team" is not a change of address: only a named place counts.
      const place = properNoun(m[1] ?? '');
      return place ? candidate(`Lives in ${place}`, 'fact', 0.66, 'location', { verbatim: true }) : null;
    },
  },
  {
    pattern: /^i(?:'m| am) (?:originally )?from (.+)$/i,
    build: (m) => {
      const place = properNoun(m[1] ?? '');
      return place
        ? candidate(`Is from ${place}`, 'fact', 0.5, 'origin', { verbatim: true })
        : candidate(`Is from ${m[1]}`, 'fact', 0.45);
    },
  },
  {
    pattern: /^i(?: currently| now)? work as (.+)$/i,
    build: (m) =>
      candidate(`Works as ${m[1]}`, 'fact', 0.74, isJobTitle(m[1] ?? '') ? 'occupation' : undefined),
  },
  {
    pattern: /^i(?: currently| now)? work (at|for|in) (.+)$/i,
    build: (m) => {
      const preposition = (m[1] ?? '').toLowerCase();
      // "I work at night" is true but names no employer, so it must not replace one.
      const named = preposition !== 'in' && properNoun(m[2] ?? '') !== null;
      return candidate(`Works ${preposition} ${m[2]}`, 'fact', 0.6, named ? 'employer' : undefined);
    },
  },
  {
    pattern: /^i(?:'m| am) (?:a |an )?(?:big |huge |massive )?fan of (.+)$/i,
    build: (m) => (isSmallTalk(m[1] ?? '') ? null : candidate(`Likes ${m[1]}`, 'preference', 0.55)),
  },
  {
    pattern:
      /^i(?:'m| am)(?: currently| now)? (learning|studying|training for|preparing for|working on|writing|building) (.+)$/i,
    build: (m) => {
      if (isSmallTalk(m[2] ?? '')) return null;
      const verb = (m[1] ?? '').toLowerCase();
      const isGoal = verb === 'learning' || verb === 'training for' || verb === 'preparing for';
      return candidate(`Is ${verb} ${m[2]}`, isGoal ? 'goal' : 'fact', isGoal ? 0.72 : 0.6);
    },
  },
  {
    pattern:
      /^(?:i want to|i wanna|i'd like to|i would like to|i'm trying to|i am trying to|i plan to|i'm planning to|i am planning to|i hope to|i'm hoping to|i'm aiming to|i aim to|my goal is to|my dream is to)\s+(.+)$/i,
    build: (m) => (isSmallTalk(m[1] ?? '') ? null : candidate(`Wants to ${m[1]}`, 'goal', 0.8)),
  },
  {
    pattern: /^i need to (.+)$/i,
    build: (m) => (isSmallTalk(m[1] ?? '') ? null : candidate(`Needs to ${m[1]}`, 'goal', 0.65)),
  },
  {
    pattern:
      /^i(?:'m| am) (visiting|going to|travelling to|traveling to|flying to|moving to|starting|leaving|attending) (.+)$/i,
    build: (m, clause) =>
      hasTime(clause) ? candidate(`Is ${(m[1] ?? '').toLowerCase()} ${m[2]}`, 'event', 0.7) : null,
  },
  {
    pattern:
      /^i (?:just |finally )?(got|landed|received|won|booked|accepted|lost|passed|failed|started|finished|quit) (.+)$/i,
    build: (m) => {
      const verb = (m[1] ?? '').toLowerCase();
      const needsMilestone = ['got', 'received', 'won', 'booked', 'accepted', 'lost'].includes(verb);
      if (needsMilestone && !MILESTONE_WORDS.test(m[2] ?? '')) return null;
      return candidate(`${capitalize(verb)} ${m[2]}`, 'event', 0.75);
    },
  },
  {
    pattern: /^i(?:'ve got| have got| have|'ve) ((?:an?|my|the|two|three|four|five) .+)$/i,
    build: (m, clause) => {
      const what = m[1] ?? '';
      if (isSmallTalk(what.replace(/^(?:an?|my|the)\s+/i, ''))) return null;
      if (hasTime(clause) || APPOINTMENT_WORDS.test(what)) return candidate(`Has ${what}`, 'event', 0.75);
      if (FAMILY_WORDS.test(what)) return candidate(`Has ${what}`, 'fact', 0.5);
      return null;
    },
  },
  {
    pattern: /^my (.+?) (is|are|starts?|begins?|ends?) (.+)$/i,
    build: (m, clause) => {
      const subject = m[1] ?? '';
      const verb = (m[2] ?? '').toLowerCase();
      const rest = m[3] ?? '';
      const favourite = subject.match(/^favou?rite (.+)$/i);
      if (favourite) {
        const thing = (favourite[1] ?? '').toLowerCase();
        return candidate(`Favourite ${thing} is ${rest}`, 'preference', 0.5, `favourite:${thing}`);
      }
      if (hasTime(clause)) return candidate(`${capitalize(subject)} ${verb} ${rest}`, 'event', 0.7);
      // No slot for relations: a sister can be a nurse and be called Anna, and both stay true.
      if (RELATION_WORDS.test(subject))
        return candidate(`${capitalize(subject)} ${verb} ${rest}`, 'fact', 0.5);
      return null;
    },
  },
  {
    pattern: /^i (?:really |absolutely |just |do )?(love|like|enjoy|adore|prefer)\s+(.+)$/i,
    build: (m) =>
      isSmallTalk(m[2] ?? '')
        ? null
        : candidate(
            `${(m[1] ?? '').toLowerCase() === 'prefer' ? 'Prefers' : 'Likes'} ${m[2]}`,
            'preference',
            0.55,
          ),
  },
  {
    pattern:
      /^i (?:really |absolutely )?(?:hate|dislike|can't stand|cannot stand|don't like|do not like|don't enjoy)\s+(.+)$/i,
    build: (m) => (isSmallTalk(m[1] ?? '') ? null : candidate(`Dislikes ${m[1]}`, 'preference', 0.55)),
  },
  {
    pattern: /^i (work|think|study|focus|sleep|learn|write|feel) best (.+)$/i,
    build: (m) => candidate(`${thirdPerson(m[1] ?? '')} best ${m[2]}`, 'preference', 0.6),
  },
  {
    pattern: /^i (always|usually|often|never|rarely|sometimes|normally|mostly) (\w+)(.*)$/i,
    build: (m) => {
      const verb = (m[2] ?? '').toLowerCase();
      const rest = m[3] ?? '';
      // Only a plain present-tense verb can be conjugated safely. Past tense ("always wanted"),
      // negatives ("usually don't") and a second adverb ("never really") are left alone.
      if (!isBaseVerb(verb) || rest.startsWith("'")) return null;
      return candidate(`${(m[1] ?? '').toLowerCase()} ${thirdPerson(verb)}${rest}`, 'fact', 0.5);
    },
  },
  {
    pattern:
      /^i (mix up|have trouble|have difficulty|struggle|tend|keep|forget|avoid|speak|play|own|use|confuse|ramble|freeze|panic|procrastinate|cook|teach|manage|lead|practise|practice|find|get)\b(.*)$/i,
    build: (m) => {
      const rest = m[2] ?? '';
      if (rest.trim().length === 0 || isSmallTalk(rest)) return null;
      return candidate(`${thirdPerson(m[1] ?? '')}${rest}`, 'fact', 0.6);
    },
  },
  {
    pattern:
      /^i(?:'m| am) ((?:an? )?(?:vegetarian|vegan|pescatarian|married|single|divorced|retired|pregnant|left-handed|right-handed|colou?r-?blind|dyslexic|diabetic|deaf|introverted|extroverted|shy|beginner|intermediate|bilingual|self-employed|unemployed|night owl|morning person)|fluent in .+)$/i,
    build: (m) => candidate(`Is ${m[1]}`, 'fact', 0.7),
  },
  {
    pattern: /^i(?:'m| am)(?: currently| now)? (an?) (.+)$/i,
    build: (m) => {
      const what = m[2] ?? '';
      if (/^(?:bit|little|lot|fan)\b/i.test(what)) return null;
      return candidate(`Is ${m[1]} ${what}`, 'fact', 0.7, isJobTitle(what) ? 'occupation' : undefined);
    },
  },
];

/** Splits a message into first-person clauses and drops questions, conditionals and filler. */
export function splitClauses(message: string): string[] {
  const text = message.slice(0, MAX_EXTRACTION_CHARS).replace(/[‘’]/g, "'").replace(/\s+/g, ' ').trim();
  const clauses: string[] = [];
  for (const sentence of text.split(SENTENCE_BREAK)) {
    // A question tells us what the user wants to know, not something durable about them.
    if (sentence.endsWith('?')) continue;
    // "If I don't get the visa, I'm moving to Canada" states a possibility, not a fact.
    if (/\b(?:if|unless)\b/i.test(sentence)) continue;
    for (const part of sentence.split(CLAUSE_BREAK)) {
      const cleaned = trimTrailing(part.replace(FILLERS, ''));
      if (cleaned) clauses.push(cleaned);
    }
  }
  return clauses;
}

/** Extracts memory candidates from one user message. Returns an empty list when nothing matches. */
export function extractCandidates(message: string): MemoryCandidate[] {
  const seen = new Set<string>();
  const out: MemoryCandidate[] = [];
  for (const clause of splitClauses(message)) {
    for (const rule of RULES) {
      const match = clause.match(rule.pattern);
      if (!match) continue;
      const result = rule.build(match, clause);
      if (!result) continue;
      const key = result.text.toLowerCase();
      if (!seen.has(key)) {
        seen.add(key);
        out.push(result);
      }
      break;
    }
  }
  return out;
}

export interface Salience {
  /** 0..1: how likely the message is to contain something worth remembering. */
  score: number;
  worthRemembering: boolean;
}

/**
 * Cheap gate that decides whether a message is worth sending to the (slower,
 * rate-limited) LLM extractor. Any first-person statement passes, including
 * ones the rules above cannot parse, since those are exactly what the LLM
 * extractor is for. This hand-written score is the baseline that the trained
 * classifier in the roadmap has to beat.
 */
export function salience(message: string, threshold = 0.45): Salience {
  const text = message.trim().slice(0, MAX_EXTRACTION_CHARS);
  const words = text.length === 0 ? 0 : text.split(/\s+/).length;
  // Scored in whole points out of 100, so the comparison never depends on floating-point rounding.
  let points = 10;
  if (/\b(?:i|i'm|i've|i'd|my|me|mine)\b/i.test(text)) points += 35;
  if (extractCandidates(text).length > 0) points += 40;
  if (hasTime(text)) points += 10;
  if (words < 3) points -= 30;
  if (/^[^.!]*\?$/.test(text)) points -= 30;
  const clamped = Math.min(100, Math.max(0, points));
  return { score: clamped / 100, worthRemembering: clamped >= Math.round(threshold * 100) };
}
