/**
 * One test per defect found in review, using the sentence that exposed it.
 * These are the cases most likely to come back if the rules are loosened.
 */
import { describe, expect, it } from 'vitest';
import {
  buildPrompt,
  cosine,
  createExport,
  createPersona,
  decodeEvent,
  extractCandidates,
  HASHING_CALIBRATION,
  HashingEmbedder,
  isNegated,
  type Memory,
  parseExport,
  parseExtraction,
  readProviderChunk,
  reconcile,
  retrieve,
  STARTER_PERSONAS,
  salience,
} from '../src/index';

// Present in every runtime the tests run on; declared so the package compiles without DOM or Node types.
declare const performance: { now(): number };

const NOW = Date.UTC(2026, 10, 29);
const texts = (message: string) => extractCandidates(message).map((c) => c.text);
const attributes = (message: string) => extractCandidates(message).map((c) => c.attribute);

function memory(partial: Partial<Memory> & Pick<Memory, 'id' | 'text'>): Memory {
  return {
    type: 'fact',
    importance: 0.5,
    createdAt: NOW,
    recallCount: 0,
    status: 'active',
    companionId: 'mira',
    ...partial,
  };
}

let counter = 0;
const context = () => ({
  now: NOW,
  companionId: 'mira',
  newId: () => `new-${++counter}`,
  duplicateThreshold: HASHING_CALIBRATION.duplicate,
});

describe('slots are only filled from named values', () => {
  it('does not read idioms as a name', () => {
    expect(texts('Call me crazy, but I love pineapple on pizza.')).toEqual(['Likes pineapple on pizza']);
    expect(texts('Please call me back later')).toEqual([]);
    expect(texts('My name is not important')).toEqual([]);
  });

  it('keeps a real name exactly as written', () => {
    expect(extractCandidates('My name is My Nguyen')).toEqual([
      { text: 'Name is My Nguyen', type: 'fact', importance: 0.8, attribute: 'name' },
    ]);
  });

  it('does not read "stay in touch" or "moved to a new team" as an address', () => {
    expect(texts('I stay in touch with my old colleagues')).toEqual([]);
    expect(texts('I moved to a new team at work')).toEqual([]);
  });

  it('cuts the place at the end of its name, whatever follows', () => {
    expect(texts('I moved to Paris five years ago')).toEqual(['Lives in Paris']);
    expect(texts('I live in New York with my partner')).toEqual(['Lives in New York']);
    expect(texts('I live in the Netherlands')).toEqual(['Lives in the Netherlands']);
  });

  it('keeps an unnamed place as a plain fact that replaces nothing', () => {
    expect(extractCandidates('I live in a small village near the coast')).toEqual([
      { text: 'Lives in a small village near the coast', type: 'fact', importance: 0.5 },
    ]);
  });

  it('only treats a named organisation as an employer', () => {
    expect(attributes('I work at Northwind')).toEqual(['employer']);
    expect(attributes('I work at night')).toEqual([undefined]);
    expect(attributes('I work as part of a small team')).toEqual([undefined]);
  });

  it('does not let an idiom replace a true memory', () => {
    const northwind = memory({ id: 'n', text: 'Works at Northwind', attribute: 'employer' });
    const result = reconcile([northwind], extractCandidates('I work at night'), context());
    expect(result.replaced).toEqual([]);
    expect(result.memories.filter((m) => m.status === 'active').map((m) => m.text)).toEqual([
      'Works at Northwind',
      'Works at night',
    ]);
  });
});

describe('facts a person can have several of do not replace each other', () => {
  it('gives relations no slot', () => {
    expect(attributes('My sister is a nurse')).toEqual([undefined]);
    const nurse = memory({ id: 's', text: 'Sister is a nurse' });
    const result = reconcile([nurse], extractCandidates('My sister is called Anna'), context());
    expect(result.replaced).toEqual([]);
    expect(result.memories.every((m) => m.status === 'active')).toBe(true);
  });

  it('only treats a plain job title as an occupation', () => {
    expect(attributes("I'm a data analyst")).toEqual(['occupation']);
    expect(attributes("I'm a senior data analyst")).toEqual(['occupation']);
    expect(attributes("I'm a nervous driver")).toEqual([undefined]);
    expect(attributes("I'm a part-time driver")).toEqual([undefined]);
  });

  it('keeps both when one message fills the same slot twice', () => {
    const result = reconcile(
      [],
      [
        { text: 'Is a student', type: 'fact', importance: 0.7, attribute: 'occupation' },
        { text: 'Is a driver', type: 'fact', importance: 0.7, attribute: 'occupation' },
      ],
      context(),
    );
    expect(result.replaced).toEqual([]);
    expect(result.added).toHaveLength(2);
  });
});

describe('a statement and its denial are different memories', () => {
  const embedder = new HashingEmbedder();
  const embedded = (text: string) => ({ model: embedder.id, vector: embedder.embedOne(text) });

  it('tokenises them differently', () => {
    expect(cosine(embedder.embedOne('Is vegetarian'), embedder.embedOne('Is not vegetarian'))).toBeLessThan(
      0.9,
    );
    expect(cosine(embedder.embedOne('Eats meat'), embedder.embedOne("Doesn't eat meat"))).toBeLessThan(0.9);
  });

  it('recognises negation', () => {
    expect(isNegated('Is not vegetarian')).toBe(true);
    expect(isNegated("Doesn't eat meat")).toBe(true);
    expect(isNegated('Has no siblings')).toBe(true);
    expect(isNegated('Is vegetarian')).toBe(false);
    expect(isNegated('Plays the piano at night')).toBe(false);
  });

  it('replaces a memory with its exact opposite instead of reinforcing it', () => {
    const veg = memory({
      id: 'v',
      text: 'Is vegetarian',
      importance: 0.7,
      embedding: embedded('Is vegetarian'),
    });
    const result = reconcile(
      [veg],
      [
        {
          text: 'Is not vegetarian',
          type: 'fact',
          importance: 0.7,
          embedding: embedded('Is not vegetarian'),
        },
      ],
      context(),
    );
    expect(result.reinforced).toEqual([]);
    expect(result.replaced.map((r) => r.old.id)).toEqual(['v']);
    expect(result.memories.filter((m) => m.status === 'active').map((m) => m.text)).toEqual([
      'Is not vegetarian',
    ]);
  });

  it('never treats opposite polarity as a near-duplicate, however similar the vectors', () => {
    const vector = [1, 0, 0];
    const known = memory({ id: 'k', text: 'Wants to move to Berlin', embedding: { model: 'm', vector } });
    const result = reconcile(
      [known],
      [
        {
          text: 'No longer plans a move to Berlin',
          type: 'goal',
          importance: 0.6,
          embedding: { model: 'm', vector },
        },
      ],
      context(),
    );
    expect(result.reinforced).toEqual([]);
    expect(result.added).toHaveLength(1);
  });
});

describe('extracted text is never garbled', () => {
  it('keeps nothing when the word after a frequency adverb is not a present-tense verb', () => {
    expect(texts('I always wanted to be a pilot')).toEqual([]);
    expect(texts("I usually don't eat breakfast")).toEqual([]);
    expect(texts('I never really learned to swim')).toEqual([]);
    expect(texts('I never was good at maths')).toEqual([]);
    expect(texts('I always need coffee in the morning')).toEqual(['Always needs coffee in the morning']);
  });

  it('rewrites "I was" correctly and leaves a capital I in a name alone', () => {
    expect(texts('I started learning piano when I was six')).toEqual([
      'Started learning piano when they were six',
    ]);
    expect(texts("I'm writing a paper on World War I")).toEqual(['Is writing a paper on World War I']);
  });

  it('does not end a sentence at an abbreviation', () => {
    expect(texts('I live in St. Louis.')).toEqual(['Lives in St. Louis']);
    expect(texts("I'm from St. Petersburg")).toEqual(['Is from St. Petersburg']);
    expect(texts('I work for Dr. Patel at the clinic')).toEqual(['Works for Dr. Patel at the clinic']);
  });
});

describe('the salience gate', () => {
  it('passes first-person statements the rules cannot parse, so the LLM extractor sees them', () => {
    for (const message of [
      "I'm scared of flying",
      'I grew up in Nairobi',
      'My mother has dementia and I look after her',
      'I was diagnosed with ADHD as a child',
    ]) {
      expect(extractCandidates(message)).toEqual([]);
      expect(salience(message).worthRemembering).toBe(true);
    }
  });

  it('sits exactly on the threshold for a bare first-person statement', () => {
    expect(salience('I grew up in Nairobi').score).toBe(0.45);
  });
});

describe('small talk, conditionals and lookalike words are ignored', () => {
  it.each([
    'I want to ask you something',
    'I want to thank you for your help',
    'I need to go now',
    'I love it!',
    'I get it now, thanks',
  ])('keeps nothing from "%s"', (message) => {
    expect(texts(message)).toEqual([]);
  });

  it('does not turn a condition into a fact', () => {
    expect(texts("If I don't get the visa, I'm moving to Canada next year")).toEqual([]);
    expect(texts("I'm moving to Canada next year unless the offer falls through")).toEqual([]);
  });

  it('matches keywords as whole words', () => {
    expect(texts('I have the latest version installed')).toEqual([]);
    expect(texts('I have an example for you')).toEqual([]);
    expect(texts('I have an exam on Friday')).toEqual(['Has an exam on Friday']);
  });
});

describe('HashingEmbedder signs', () => {
  it('lets unrelated texts cancel out instead of always scoring positive', () => {
    const embedder = new HashingEmbedder();
    const words =
      'spreadsheet formula error column budget invoice garden tomato soil rain bicycle chain gear helmet violin string bow concert passport visa border airport recipe flour oven yeast kernel thread mutex scheduler glacier moraine valley summit'.split(
        ' ',
      );
    const vectors = Array.from({ length: 12 }, (_, i) =>
      embedder.embedOne(words.slice(i * 3, i * 3 + 3).join(' ')),
    );
    let sum = 0;
    let pairs = 0;
    let positive = 0;
    for (let i = 0; i < vectors.length; i++) {
      for (let j = i + 1; j < vectors.length; j++) {
        const value = cosine(vectors[i] ?? [], vectors[j] ?? []);
        sum += value;
        pairs += 1;
        if (value > 0) positive += 1;
      }
    }
    expect(Math.abs(sum / pairs)).toBeLessThan(0.05);
    expect(positive).toBeLessThan(pairs);
  });

  it('does not recall unrelated memories for a long unrelated message', () => {
    const embedder = new HashingEmbedder();
    const known = [
      'Lives in Lisbon',
      'Favourite language is Python',
      'Is allergic to peanuts',
      'Wants to run a marathon',
    ].map((text, i) =>
      memory({
        id: `m${i}`,
        text,
        importance: 0.9,
        embedding: { model: embedder.id, vector: embedder.embedOne(text) },
      }),
    );
    const message =
      'The quarterly spreadsheet has a broken formula in the totals column, so the budget summary shows an error and the invoice figures for the supplier do not add up at all.';
    expect(
      retrieve(embedder.embedOne(message), known, {
        now: NOW,
        model: embedder.id,
        minRelevance: embedder.calibration.minRelevance,
      }),
    ).toEqual([]);
  });
});

describe('untrusted input is handled in bounded time', () => {
  it('extracts from a message with a very long run of punctuation quickly', () => {
    const started = performance.now();
    extractCandidates(`I love ${'!'.repeat(200_000)}x`);
    salience(`I love ${','.repeat(200_000)}x`);
    expect(performance.now() - started).toBeLessThan(500);
  });

  it('parses hostile model output quickly', () => {
    const started = performance.now();
    expect(parseExtraction('{'.repeat(200_000), new Set())).toEqual([]);
    expect(performance.now() - started).toBeLessThan(500);
  });
});

describe('smaller findings', () => {
  it('sends no history when maxHistory is zero', () => {
    const persona = STARTER_PERSONAS[0];
    if (!persona) throw new Error('missing starter persona');
    const { messages, breakdown } = buildPrompt({
      persona,
      userName: 'Alex',
      memories: [],
      history: [
        { role: 'user', content: 'earlier' },
        { role: 'assistant', content: 'reply' },
      ],
      userMessage: 'now',
      maxHistory: 0,
    });
    expect(messages.map((m) => m.role)).toEqual(['system', 'user']);
    expect(breakdown.historyCount).toBe(0);
  });

  it('returns nothing for a negative k', () => {
    const embedder = new HashingEmbedder();
    const known = [
      memory({
        id: 'a',
        text: 'Likes hiking',
        embedding: { model: embedder.id, vector: embedder.embedOne('Likes hiking') },
      }),
    ];
    expect(retrieve(embedder.embedOne('hiking'), known, { now: NOW, k: -1, minRelevance: 0 })).toEqual([]);
  });

  it('finds the JSON even when the surrounding prose contains braces', () => {
    const raw =
      'Using the format {"memories": [...]} as asked:\n{"memories":[{"text":"Lives in Berlin","type":"fact","importance":null,"attribute":"none"}]}\nHope {that} helps.';
    expect(parseExtraction(raw, new Set())).toEqual([
      { text: 'Lives in Berlin', type: 'fact', importance: 0.5 },
    ]);
  });

  it('ignores attributes that are not real slots', () => {
    const raw = JSON.stringify({
      memories: [
        { text: 'Likes tea', type: 'preference', importance: 0.4, attribute: 'N/A' },
        { text: 'Lives in Berlin', type: 'fact', importance: 0.7, attribute: ' Location ' },
      ],
    });
    expect(parseExtraction(raw, new Set()).map((c) => c.attribute)).toEqual([undefined, 'location']);
  });

  it('always writes an export file that it can read back', () => {
    const file = createExport({
      profileName: 'A'.repeat(500),
      companions: [createPersona({ id: 'c', name: 'N'.repeat(200), role: 'r'.repeat(500) })],
      memories: [memory({ id: 'long', text: 'x'.repeat(2000) })],
      messages: [{ id: 'm', companionId: 'c', role: 'user', text: 'y'.repeat(50_000), createdAt: NOW }],
      now: new Date(NOW),
    });
    const parsed = parseExport(JSON.stringify(file));
    expect(parsed.ok).toBe(true);
  });

  it('rejects stream events with the wrong shape', () => {
    expect(decodeEvent('{"type":"delta"}')).toBeNull();
    expect(decodeEvent('{"type":"delta","text":42}')).toBeNull();
    expect(decodeEvent('{"type":"meta","provider":"groq"}')).toBeNull();
    expect(decodeEvent('{"type":"done","usage":{"promptTokens":"many"}}')).toEqual({ type: 'done' });
    expect(decodeEvent('{"type":"error"}')).toEqual({ type: 'error', message: 'unknown error' });
  });

  it('reports a provider error chunk instead of treating it as an empty one', () => {
    expect(readProviderChunk('{"error":{"message":"rate limit reached"}}')).toEqual({
      finished: true,
      error: 'rate limit reached',
    });
    expect(readProviderChunk('{"error":"overloaded"}')).toEqual({ finished: true, error: 'overloaded' });
  });
});
