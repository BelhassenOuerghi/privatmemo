import { describe, expect, it } from 'vitest';
import {
  type Conversation,
  evidenceIds,
  parseLocomo,
  parseSessionTime,
  type Question,
} from '../benchmark/locomo';
import { clusterBootstrap, outcomeAt, pairedDifference, reciprocalRank, seeded } from '../benchmark/metrics';
import { bm25, bm25Scores, dense, engineScore, fuse, hybrid, recentWindow } from '../benchmark/retrievers';

describe('reading the dataset', () => {
  it('reads a session date', () => {
    expect(parseSessionTime('1:56 pm on 8 May, 2023')).toBe(Date.UTC(2023, 4, 8, 13, 56));
    expect(parseSessionTime('12:05 am on 1 January, 2024')).toBe(Date.UTC(2024, 0, 1, 0, 5));
    expect(parseSessionTime('12:30 pm on 15 July, 2023')).toBe(Date.UTC(2023, 6, 15, 12, 30));
  });

  it('gives null for a date it cannot read, instead of guessing', () => {
    for (const value of ['yesterday', '25:00 on 8 May, 2023', '1:56 pm on 8 Mai, 2023', undefined, 42]) {
      expect(parseSessionTime(value)).toBeNull();
    }
  });

  it('reads evidence in each of the ways the file writes it', () => {
    expect(evidenceIds(['D1:3', 'D2:15'])).toEqual(['D1:3', 'D2:15']);
    expect(evidenceIds("['D1:3']")).toEqual(['D1:3']);
    expect(evidenceIds('D8:6; D9:17')).toEqual(['D8:6', 'D9:17']);
    expect(evidenceIds(['D1:3', 'D1:3'])).toEqual(['D1:3']);
    expect(evidenceIds(undefined)).toEqual([]);
    expect(evidenceIds('none')).toEqual([]);
  });

  // A made-up conversation in the dataset's shape; none of this is dataset content.
  const raw = [
    {
      sample_id: 'made-up',
      conversation: {
        speaker_a: 'Ada',
        speaker_b: 'Ben',
        session_2_date_time: '9:00 am on 2 March, 2024',
        session_2: [
          { speaker: 'Ben', dia_id: 'D2:1', text: 'I adopted a cat.', blip_caption: 'a grey cat on a sofa' },
        ],
        session_1_date_time: '9:00 am on 1 March, 2024',
        session_1: [
          { speaker: 'Ada', dia_id: 'D1:1', text: 'I moved to Porto.' },
          { speaker: 'Ben', dia_id: 'D1:2', text: 'How do you like it?' },
        ],
      },
      qa: [
        { question: 'Where did Ada move?', answer: 'Porto', evidence: ['D1:1'], category: 4 },
        { question: 'What did Ben adopt?', answer: 'a cat', evidence: "['D2:1']", category: '1' },
        { question: 'Has no evidence', answer: 'x', evidence: [], category: 4 },
        { question: 'Names a turn that is not there', answer: 'x', evidence: ['D9:9'], category: 4 },
        {
          question: 'Has a category this benchmark does not know',
          answer: 'x',
          evidence: ['D1:1'],
          category: 9,
        },
      ],
    },
  ];

  it('puts the turns in order, with the session date and a shared picture as its caption', () => {
    const { conversations } = parseLocomo(raw);
    const [conversation] = conversations;
    expect(conversation?.turns.map((turn) => [turn.id, turn.index, turn.session, turn.speaker])).toEqual([
      ['D1:1', 0, 1, 'Ada'],
      ['D1:2', 1, 1, 'Ben'],
      ['D2:1', 2, 2, 'Ben'],
    ]);
    expect(conversation?.turns[0]?.time).toBe(Date.UTC(2024, 2, 1, 9));
    expect(conversation?.turns[2]?.text).toBe('I adopted a cat. [shares a picture: a grey cat on a sofa]');
  });

  it('keeps the questions it can score and counts the ones it leaves out', () => {
    const { conversations, excluded } = parseLocomo(raw);
    expect(conversations[0]?.questions).toEqual([
      {
        id: 'made-up#1',
        conversation: 'made-up',
        text: 'Where did Ada move?',
        category: 4,
        evidence: ['D1:1'],
      },
      {
        id: 'made-up#2',
        conversation: 'made-up',
        text: 'What did Ben adopt?',
        category: 1,
        evidence: ['D2:1'],
      },
    ]);
    expect(excluded).toEqual({ noEvidence: 1, unknownEvidence: 1 });
  });

  it('refuses a file that is not a list of conversations', () => {
    expect(() => parseLocomo({})).toThrow('expected a list of conversations');
  });
});

const conversation: Conversation = {
  id: 'c',
  questions: [],
  turns: [
    'Ada: I moved to Porto last spring.',
    'Ben: How do you like the weather there?',
    'Ada: The weather is mild, and the food is wonderful.',
    'Ben: I adopted a grey cat called Miso.',
  ].map((text, index) => ({
    id: `D1:${index + 1}`,
    index,
    session: 1,
    speaker: text.slice(0, 3),
    text,
    time: Date.UTC(2024, 0, 1 + index * 40),
  })),
};
const ask = (text: string): Question => ({ id: 'q', conversation: 'c', text, category: 4, evidence: [] });

describe('retrieval methods', () => {
  it('BM25 scores a turn by the rare words it shares with the question', () => {
    const documents = [['cat', 'grey'], ['weather', 'mild'], ['weather', 'food'], []];
    const scores = bm25Scores(documents, ['cat', 'weather']);
    // "cat" is in one document and "weather" in two, so the cat document scores highest.
    expect(scores[0]).toBeGreaterThan(scores[1] as number);
    expect(scores[1]).toBeGreaterThan(0);
    expect(scores[3]).toBe(0);
    expect(bm25Scores(documents, ['absent'])).toEqual([0, 0, 0, 0]);
    expect(bm25Scores([], ['cat'])).toEqual([]);
  });

  it('BM25 prefers the shorter of two turns that match equally', () => {
    const [short, long] = bm25Scores([['cat'], ['cat', 'and', 'many', 'other', 'words', 'besides']], ['cat']);
    expect(short).toBeGreaterThan(long as number);
  });

  it('BM25 as a method ranks the answering turn first, and keeps the order of the conversation for ties', async () => {
    const find = await bm25.prepare(conversation);
    expect((await find(ask('What cat did Ben adopt?')))[0]).toBe('D1:4');
    // Nothing matches: every score is zero, so the turns come back in their own order.
    expect(await find(ask('zebra'))).toEqual(['D1:1', 'D1:2', 'D1:3', 'D1:4']);
  });

  it('the recent window ignores the question and returns the newest turns first', async () => {
    const find = await recentWindow.prepare(conversation);
    expect(await find(ask('anything'))).toEqual(['D1:4', 'D1:3', 'D1:2', 'D1:1']);
  });

  /** An embedder for tests: one dimension per keyword. */
  const keywords = ['porto', 'weather', 'cat'];
  const embedder = {
    embed: async (texts: string[]) =>
      texts.map((text) => keywords.map((word) => (text.toLowerCase().includes(word) ? 1 : 0))),
  };

  it('a dense method ranks by cosine similarity', async () => {
    const find = await dense('test', '', embedder).prepare(conversation);
    expect((await find(ask('Tell me about the cat')))[0]).toBe('D1:4');
    expect((await find(ask('Porto?')))[0]).toBe('D1:1');
  });

  it("the app's formula lets recency decide between turns that are equally relevant", async () => {
    // Turns 2 and 3 both mention the weather; turn 3 is forty days newer.
    const byRelevance = await dense('test', '', embedder).prepare(conversation);
    const withRecency = await engineScore('test', '', embedder).prepare(conversation);
    expect((await byRelevance(ask('weather')))[0]).toBe('D1:2');
    expect((await withRecency(ask('weather')))[0]).toBe('D1:3');
  });

  it('rank fusion adds up 1 / (60 + rank) over the rankings', () => {
    // Both rankings put c last, so it stays last.
    expect(
      fuse([
        ['a', 'b', 'c'],
        ['b', 'a', 'c'],
      ])[2],
    ).toBe('c');
    // a and c are first in one ranking and last in the other; that adds up to slightly more than
    // being second in both. The tie between a and c is settled by the first ranking.
    expect(
      fuse([
        ['a', 'b', 'c'],
        ['c', 'b', 'a'],
      ]),
    ).toEqual(['a', 'c', 'b']);
    // A turn only one ranking knows about is still ranked.
    expect(fuse([['a'], ['b']])).toEqual(['a', 'b']);
    expect(fuse([])).toEqual([]);
  });

  it('a hybrid asks both methods and fuses what they return', async () => {
    const find = await hybrid('test', '', bm25, dense('test', '', embedder)).prepare(conversation);
    expect((await find(ask('What cat did Ben adopt?')))[0]).toBe('D1:4');
  });
});

describe('metrics', () => {
  it('tells "all the evidence" from "some of it"', () => {
    const ranking = ['a', 'b', 'c', 'd'];
    expect(outcomeAt(ranking, ['b'], 2)).toEqual({ any: true, all: true });
    expect(outcomeAt(ranking, ['b', 'd'], 2)).toEqual({ any: true, all: false });
    expect(outcomeAt(ranking, ['b', 'd'], 4)).toEqual({ any: true, all: true });
    expect(outcomeAt(ranking, ['d'], 2)).toEqual({ any: false, all: false });
    expect(outcomeAt(ranking, [], 2)).toEqual({ any: false, all: false });
  });

  it('gives the reciprocal rank of the first turn that holds the answer', () => {
    expect(reciprocalRank(['a', 'b', 'c'], ['c', 'b'])).toBe(0.5);
    expect(reciprocalRank(['a', 'b', 'c'], ['z'])).toBe(0);
  });

  it('draws the same random numbers for the same seed, and different ones for another', () => {
    const [first, again, other] = [seeded(7), seeded(7), seeded(8)];
    const draw = (random: () => number) => [random(), random(), random()];
    const numbers = draw(first);
    expect(draw(again)).toEqual(numbers);
    expect(draw(other)).not.toEqual(numbers);
    expect(numbers.every((value) => value >= 0 && value < 1)).toBe(true);
  });

  const groups = (sizes: number[]) =>
    sizes.flatMap((size, group) => Array.from({ length: size }, () => `g${group}`));

  it('puts an interval around the mean that is the same every time for the same seed', () => {
    const values = [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0];
    const interval = clusterBootstrap(values, groups([4, 4, 4]), { seed: 3 });
    expect(interval.mean).toBeCloseTo(7 / 12);
    expect(interval.low).toBeLessThanOrEqual(interval.mean);
    expect(interval.high).toBeGreaterThanOrEqual(interval.mean);
    expect(clusterBootstrap(values, groups([4, 4, 4]), { seed: 3 })).toEqual(interval);
  });

  it('is wider when the answers go together within a conversation than when they are spread evenly', () => {
    // The same sixty answers, half of them right. Clustered: each conversation is all right or all wrong.
    const clustered = Array.from({ length: 60 }, (_, index) => (Math.floor(index / 10) % 2 === 0 ? 1 : 0));
    const spread = Array.from({ length: 60 }, (_, index) => index % 2);
    const tens = groups([10, 10, 10, 10, 10, 10]);
    const width = (values: number[]) => {
      const interval = clusterBootstrap(values, tens);
      return interval.high - interval.low;
    };
    expect(width(spread)).toBe(0);
    expect(width(clustered)).toBeGreaterThan(0.3);
  });

  it('gives no interval for a single conversation, rather than a falsely narrow one', () => {
    const interval = clusterBootstrap([1, 0, 1], ['only', 'only', 'only']);
    expect(interval.mean).toBeCloseTo(2 / 3);
    expect(interval.low).toBeNaN();
    expect(interval.high).toBeNaN();
  });

  it('compares two methods on the same questions, so what they share cancels out', () => {
    // Method a is right wherever b is, and on one more question in every conversation.
    const b = [1, 0, 0, 1, 0, 0, 1, 0, 0];
    const a = [1, 1, 0, 1, 1, 0, 1, 1, 0];
    const difference = pairedDifference(a, b, groups([3, 3, 3]));
    expect(difference.mean).toBeCloseTo(1 / 3);
    // Every conversation shows the same gain, so there is no doubt about it.
    expect(difference.low).toBeCloseTo(1 / 3);
    expect(difference.high).toBeCloseTo(1 / 3);
  });
});
