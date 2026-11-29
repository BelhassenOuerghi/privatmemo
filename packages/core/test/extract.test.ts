import { describe, expect, it } from 'vitest';
import { extractCandidates, salience, splitClauses, thirdPerson } from '../src/index';

const texts = (message: string) => extractCandidates(message).map((c) => c.text);

describe('splitClauses', () => {
  it('splits on conjunctions that start a new first-person clause', () => {
    expect(splitClauses("I'm a data analyst and I want to move into machine learning.")).toEqual([
      "I'm a data analyst",
      'I want to move into machine learning',
    ]);
  });

  it('does not split inside a clause that merely mentions "I"', () => {
    expect(splitClauses("I ramble when I'm nervous")).toEqual(["I ramble when I'm nervous"]);
  });

  it('drops questions and filler', () => {
    expect(splitClauses('Yes please. Can you help me? Also, I live in Leeds.')).toEqual(['I live in Leeds']);
  });
});

describe('thirdPerson', () => {
  it.each([
    ['ramble', 'rambles'],
    ['study', 'studies'],
    ['mix up', 'mixes up'],
    ['have trouble', 'has trouble'],
    ['go', 'goes'],
    ['play', 'plays'],
  ])('%s -> %s', (input, expected) => {
    expect(thirdPerson(input)).toBe(expected);
  });
});

describe('extractCandidates', () => {
  it('extracts an occupation and a goal from one sentence', () => {
    const out = extractCandidates(
      "I'm a data analyst and I want to move into machine learning within a year.",
    );
    expect(out).toEqual([
      { text: 'Is a data analyst', type: 'fact', importance: 0.7, attribute: 'occupation' },
      { text: 'Wants to move into machine learning within a year', type: 'goal', importance: 0.8 },
    ]);
  });

  it('keeps only the place when someone says when they moved', () => {
    const out = extractCandidates(
      "Yes please. Also, I moved to Berlin last month, so the on-site round isn't a problem any more.",
    );
    expect(out).toEqual([{ text: 'Lives in Berlin', type: 'fact', importance: 0.66, attribute: 'location' }]);
  });

  it('treats dated plans as events', () => {
    expect(texts("I'm a beginner and I'm visiting Osaka in March.")).toEqual([
      'Is a beginner',
      'Is visiting Osaka in March',
    ]);
    expect(extractCandidates("I'm visiting Osaka in March")[0]?.type).toBe('event');
  });

  it('ignores undated plans, which are not durable', () => {
    expect(texts("I'm going to the gym")).toEqual([]);
  });

  it('rewrites first-person leftovers', () => {
    expect(texts("I have a product manager interview in two weeks and I ramble when I'm nervous.")).toEqual([
      'Has a product manager interview in two weeks',
      "Rambles when they're nervous",
    ]);
  });

  it('reads "my ... is" with a date as an event', () => {
    expect(texts("I'm studying statistics and my exams are in June.")).toEqual([
      'Is studying statistics',
      'Exams are in June',
    ]);
  });

  it('extracts preferences', () => {
    expect(extractCandidates('I really love hiking')).toEqual([
      { text: 'Likes hiking', type: 'preference', importance: 0.55 },
    ]);
    expect(texts("I can't stand open-plan offices")).toEqual(['Dislikes open-plan offices']);
    expect(texts('I think best in the morning')).toEqual(['Thinks best in the morning']);
    expect(extractCandidates('My favourite language is Python')[0]).toMatchObject({
      text: 'Favourite language is Python',
      attribute: 'favourite:language',
    });
  });

  it('only keeps milestones for generic verbs like "got"', () => {
    expect(texts('I got the interview at Northwind for the data role.')).toEqual([
      'Got the interview at Northwind for the data role',
    ]);
    expect(texts('I got a coffee')).toEqual([]);
  });

  it('extracts stable states and allergies', () => {
    expect(texts("I'm vegetarian")).toEqual(['Is vegetarian']);
    expect(extractCandidates("I'm allergic to peanuts")[0]).toMatchObject({
      text: 'Is allergic to peanuts',
      importance: 0.85,
    });
  });

  it('returns nothing for small talk and questions', () => {
    expect(texts('ok thanks')).toEqual([]);
    expect(texts('What should I cook tonight?')).toEqual([]);
    expect(texts("I'm a bit tired")).toEqual([]);
  });

  it('does not repeat the same statement twice', () => {
    expect(texts('I live in Leeds. I live in Leeds.')).toEqual(['Lives in Leeds']);
  });

  it('normalises curly apostrophes', () => {
    expect(texts('I’m vegan')).toEqual(['Is vegan']);
  });
});

describe('extraction rules', () => {
  it.each([
    ['My name is Alex', 'Name is Alex', 'fact', 'name'],
    ["I'm 34", 'Is 34 years old', 'fact', 'age'],
    ["I'm based in Paris", 'Lives in Paris', 'fact', 'location'],
    ["I'm from Canada", 'Is from Canada', 'fact', 'origin'],
    ['I work as a nurse', 'Works as a nurse', 'fact', 'occupation'],
    ['I work at Northwind', 'Works at Northwind', 'fact', 'employer'],
    ['I work in finance', 'Works in finance', 'fact', undefined],
    ["I'm a big fan of jazz", 'Likes jazz', 'preference', undefined],
    ['I prefer tea', 'Prefers tea', 'preference', undefined],
    ["I don't like mushrooms", 'Dislikes mushrooms', 'preference', undefined],
    ["I'm learning Spanish", 'Is learning Spanish', 'goal', undefined],
    ["I'd like to run a marathon", 'Wants to run a marathon', 'goal', undefined],
    ['I need to renew my passport', 'Needs to renew their passport', 'goal', undefined],
    ['I passed my driving test', 'Passed their driving test', 'event', undefined],
    ['I have an exam tomorrow', 'Has an exam tomorrow', 'event', undefined],
    ["I've got a dentist appointment", 'Has a dentist appointment', 'event', undefined],
    ['I have two kids', 'Has two kids', 'fact', undefined],
    ['My wife is a doctor', 'Wife is a doctor', 'fact', undefined],
    ['I usually work late', 'Usually works late', 'fact', undefined],
    ['I never eat breakfast', 'Never eats breakfast', 'fact', undefined],
    ['I struggle with public speaking', 'Struggles with public speaking', 'fact', undefined],
    ["I'm fluent in French", 'Is fluent in French', 'fact', undefined],
  ])('%s', (message, text, type, attribute) => {
    const [first, ...rest] = extractCandidates(message);
    expect(rest).toEqual([]);
    expect(first?.text).toBe(text);
    expect(first?.type).toBe(type);
    expect(first?.attribute).toBe(attribute);
  });

  it.each(['I have a car', 'I run', 'My flat is small', "I'm a fan"])(
    'keeps nothing from "%s"',
    (message) => {
      expect(texts(message)).toEqual([]);
    },
  );
});

describe('salience', () => {
  it('passes messages that state something about the user', () => {
    expect(salience("I'm a data analyst and I want to move into machine learning.").worthRemembering).toBe(
      true,
    );
  });

  it('blocks small talk and bare questions', () => {
    expect(salience('ok thanks').worthRemembering).toBe(false);
    expect(salience('What is the capital of France?').worthRemembering).toBe(false);
    expect(salience('').worthRemembering).toBe(false);
  });

  it('stays within 0..1', () => {
    for (const message of ['', 'hi', "I'm visiting Osaka in March and I love ramen"]) {
      const { score } = salience(message);
      expect(score).toBeGreaterThanOrEqual(0);
      expect(score).toBeLessThanOrEqual(1);
    }
  });
});
