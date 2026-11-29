/**
 * Rule-based memory extraction.
 *
 * This is the baseline extractor: a fixed set of patterns for first-person
 * statements. It runs instantly on the device, needs no model, and is what the
 * app falls back to when no language model is reachable. It is deliberately
 * narrow (English only, common phrasings only). The roadmap replaces the
 * `salience` gate with a trained classifier and measures both against the
 * LLM extractor on a benchmark.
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

const FILLERS =
  /^(?:(?:well|actually|also|btw|by the way|yes please|yes|yeah|yep|no|nope|ok|okay|so|and|but|oh|hi|hello|hey|thanks|thank you|please|sure|great|good news)\b[,!.\s]*)+/i;

const CLAUSE_BREAK =
  /(?:\s*[,;]\s*(?:(?:and|but|so|also|plus)\s+)?|\s+(?:and|but|so|also|plus)\s+)(?=(?:i|i'm|i've|i'd|my)\b)/i;

const JOB_WORDS =
  /\b(?:engineer|developer|analyst|scientist|designer|manager|teacher|nurse|doctor|student|researcher|lawyer|writer|consultant|architect|accountant|founder|chef|driver|pilot|professor|lecturer|technician|specialist|officer|assistant|director|programmer|editor|journalist|therapist|pharmacist|electrician|mechanic)\b/i;

const MILESTONE_WORDS =
  /(?:interview|offer|job|promotion|place|scholarship|grant|result|diagnos|visa|ticket|flight|contract|degree|certificate|licen[cs]e|raise|award)/i;

const APPOINTMENT_WORDS =
  /(?:interview|exam|meeting|appointment|deadline|presentation|test|wedding|surgery|trip|flight|audition|review)/i;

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

function capitalize(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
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

/** Rewrites what is left of a first-person clause so it reads as a statement about someone else. */
function swapPronouns(text: string): string {
  return text
    .replace(/\bi'm\b/gi, "they're")
    .replace(/\bi am\b/gi, 'they are')
    .replace(/\bi've\b/gi, "they've")
    .replace(/\bi'd\b/gi, "they'd")
    .replace(/\bi'll\b/gi, "they'll")
    .replace(/\bmyself\b/gi, 'themselves')
    .replace(/\bmine\b/gi, 'theirs')
    .replace(/\bmy\b/gi, 'their')
    .replace(/\bme\b/gi, 'them')
    .replace(/\bi\b/gi, 'they');
}

function tidy(text: string): string {
  return swapPronouns(text)
    .replace(/\s*,\s*(?:so|which|but|because|though|although)\b.*$/i, '')
    .replace(/\s+/g, ' ')
    .replace(/[.!,;:\s]+$/g, '')
    .trim();
}

function candidate(
  text: string,
  type: MemoryType,
  importance: number,
  attribute?: string,
): MemoryCandidate | null {
  const cleaned = tidy(text);
  if (cleaned.length < 4 || cleaned.length > 200) return null;
  const result: MemoryCandidate = { text: capitalize(cleaned), type, importance: clamp01(importance) };
  if (attribute) result.attribute = attribute;
  return result;
}

interface Rule {
  pattern: RegExp;
  /** Return null to let later rules try the clause. */
  build: (match: RegExpMatchArray, clause: string) => MemoryCandidate | null;
}

const hasTime = (clause: string) => TIME_EXPRESSION.test(clause);

const RULES: Rule[] = [
  {
    pattern:
      /^(?:my name is|i am called|i'm called|(?:please )?call me)\s+([\p{L}][\p{L}'-]*(?:\s+[\p{L}][\p{L}'-]*){0,2})$/iu,
    build: (m) => candidate(`Name is ${capitalize(m[1] ?? '')}`, 'fact', 0.8, 'name'),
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
    pattern: /^i(?: currently| now| still)? (?:live|stay)(?: now)? in (.+)$/i,
    build: (m) => candidate(`Lives in ${m[1]}`, 'fact', 0.66, 'location'),
  },
  {
    pattern: /^i(?:'m| am)(?: currently| now)? (?:living|based) in (.+)$/i,
    build: (m) => candidate(`Lives in ${m[1]}`, 'fact', 0.66, 'location'),
  },
  {
    pattern: /^i(?:'ve| have)?(?: just| recently)? moved to (.+)$/i,
    build: (m) => {
      const place = (m[1] ?? '').replace(
        /\s+(?:last|this|in|a few|a couple|two|three|four|\d+|recently|yesterday|today)\b.*$/i,
        '',
      );
      return candidate(`Lives in ${place}`, 'fact', 0.66, 'location');
    },
  },
  {
    pattern: /^i(?:'m| am) (?:originally )?from (.+)$/i,
    build: (m) => candidate(`Is from ${m[1]}`, 'fact', 0.5, 'origin'),
  },
  {
    pattern: /^i(?: currently| now)? work as (.+)$/i,
    build: (m) => candidate(`Works as ${m[1]}`, 'fact', 0.74, 'occupation'),
  },
  {
    pattern: /^i(?: currently| now)? work (at|for|in) (.+)$/i,
    build: (m) =>
      candidate(`Works ${m[1]} ${m[2]}`, 'fact', 0.6, m[1]?.toLowerCase() === 'in' ? undefined : 'employer'),
  },
  {
    pattern: /^i(?:'m| am) (?:a |an )?(?:big |huge |massive )?fan of (.+)$/i,
    build: (m) => candidate(`Likes ${m[1]}`, 'preference', 0.55),
  },
  {
    pattern:
      /^i(?:'m| am)(?: currently| now)? (learning|studying|training for|preparing for|working on|writing|building) (.+)$/i,
    build: (m) => {
      const verb = (m[1] ?? '').toLowerCase();
      const isGoal = verb === 'learning' || verb === 'training for' || verb === 'preparing for';
      return candidate(`Is ${verb} ${m[2]}`, isGoal ? 'goal' : 'fact', isGoal ? 0.72 : 0.6);
    },
  },
  {
    pattern:
      /^(?:i want to|i wanna|i'd like to|i would like to|i'm trying to|i am trying to|i plan to|i'm planning to|i am planning to|i hope to|i'm hoping to|i'm aiming to|i aim to|my goal is to|my dream is to)\s+(.+)$/i,
    build: (m) => candidate(`Wants to ${m[1]}`, 'goal', 0.8),
  },
  {
    pattern: /^i need to (.+)$/i,
    build: (m) => candidate(`Needs to ${m[1]}`, 'goal', 0.65),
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
      if (RELATION_WORDS.test(subject)) {
        return candidate(`${capitalize(subject)} ${verb} ${rest}`, 'fact', 0.5, subject.toLowerCase());
      }
      return null;
    },
  },
  {
    pattern: /^i (?:really |absolutely |just |do )?(love|like|enjoy|adore|prefer)\s+(.+)$/i,
    build: (m) =>
      candidate(
        `${(m[1] ?? '').toLowerCase() === 'prefer' ? 'Prefers' : 'Likes'} ${m[2]}`,
        'preference',
        0.55,
      ),
  },
  {
    pattern:
      /^i (?:really |absolutely )?(?:hate|dislike|can't stand|cannot stand|don't like|do not like|don't enjoy)\s+(.+)$/i,
    build: (m) => candidate(`Dislikes ${m[1]}`, 'preference', 0.55),
  },
  {
    pattern: /^i (work|think|study|focus|sleep|learn|write|feel) best (.+)$/i,
    build: (m) => candidate(`${thirdPerson(m[1] ?? '')} best ${m[2]}`, 'preference', 0.6),
  },
  {
    pattern: /^i (always|usually|often|never|rarely|sometimes|normally|mostly) (\w+)(.*)$/i,
    build: (m) =>
      candidate(`${(m[1] ?? '').toLowerCase()} ${thirdPerson(m[2] ?? '')}${m[3] ?? ''}`, 'fact', 0.5),
  },
  {
    pattern:
      /^i (mix up|have trouble|have difficulty|struggle|tend|keep|forget|avoid|speak|play|own|use|confuse|ramble|freeze|panic|procrastinate|cook|teach|manage|lead|practise|practice|find|get)\b(.*)$/i,
    build: (m) => {
      const rest = m[2] ?? '';
      if (rest.trim().length === 0) return null;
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
      return candidate(`Is ${m[1]} ${what}`, 'fact', 0.7, JOB_WORDS.test(what) ? 'occupation' : undefined);
    },
  },
];

/** Splits a message into first-person clauses and drops questions and filler. */
export function splitClauses(message: string): string[] {
  const text = message.replace(/[‘’]/g, "'").replace(/\s+/g, ' ').trim();
  const clauses: string[] = [];
  for (const sentence of text.split(/(?<=[.!?])\s+/)) {
    // A question tells us what the user wants to know, not something durable about them.
    if (sentence.endsWith('?')) continue;
    for (const part of sentence.split(CLAUSE_BREAK)) {
      const cleaned = part.replace(FILLERS, '').replace(/[.!,;:\s]+$/g, '');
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
 * rate-limited) LLM extractor. This hand-written score is the baseline that the
 * trained classifier in the roadmap has to beat.
 */
export function salience(message: string, threshold = 0.45): Salience {
  const text = message.trim();
  const words = text.length === 0 ? 0 : text.split(/\s+/).length;
  let score = 0.1;
  if (/\b(?:i|i'm|i've|i'd|my|me|mine)\b/i.test(text)) score += 0.35;
  if (extractCandidates(text).length > 0) score += 0.4;
  if (hasTime(text)) score += 0.1;
  if (words < 3) score -= 0.3;
  if (/^[^.!]*\?$/.test(text)) score -= 0.3;
  const clamped = clamp01(score);
  return { score: clamped, worthRemembering: clamped >= threshold };
}
