import { describe, expect, it } from 'vitest';
import {
  type Conversation,
  parseLocomo,
  parseSessionTime,
  type Question,
  readEvidence,
} from '../benchmark/locomo';
import {
  clusterBootstrap,
  clusterInterval,
  fewestToCover,
  outcomeAt,
  outcomeAtCovering,
  pairedDifference,
  reciprocalRank,
  seeded,
  tQuantile,
  wordsAt,
} from '../benchmark/metrics';
import {
  bm25,
  bm25Scores,
  dense,
  engineScore,
  fuse,
  hybrid,
  recentWindow,
  scoresAdded,
  standardised,
} from '../benchmark/retrievers';

describe('reading the dataset', () => {
  it('reads a session date', () => {
    expect(parseSessionTime('2:15 pm on 3 March, 2024')).toBe(Date.UTC(2024, 2, 3, 14, 15));
    expect(parseSessionTime('12:05 am on 1 January, 2024')).toBe(Date.UTC(2024, 0, 1, 0, 5));
    expect(parseSessionTime('12:30 pm on 15 July, 2023')).toBe(Date.UTC(2023, 6, 15, 12, 30));
  });

  it('gives null for a date it cannot read, instead of guessing', () => {
    for (const value of [
      'yesterday',
      '2:15 on 3 March, 2024',
      '2:15 pm on 3 Maerz, 2024',
      // In range for a regular expression, out of range for a clock or a calendar.
      '25:00 pm on 3 March, 2024',
      '0:30 am on 3 March, 2024',
      '2:75 pm on 3 March, 2024',
      '2:15 pm on 32 March, 2024',
      '2:15 pm on 31 April, 2024',
      undefined,
      42,
    ]) {
      expect(parseSessionTime(value), String(value)).toBeNull();
    }
  });

  it('reads evidence in each of the ways the file writes it', () => {
    expect(readEvidence(['D1:3', 'D2:15'])).toEqual({ ids: ['D1:3', 'D2:15'], malformed: false });
    expect(readEvidence("['D1:3']")).toEqual({ ids: ['D1:3'], malformed: false });
    expect(readEvidence('D2:4; D3:1')).toEqual({ ids: ['D2:4', 'D3:1'], malformed: false });
    expect(readEvidence(['D1:3', 'D1:3'])).toEqual({ ids: ['D1:3'], malformed: false });
    expect(readEvidence(undefined)).toEqual({ ids: [], malformed: false });
    expect(readEvidence([])).toEqual({ ids: [], malformed: false });
  });

  it('puts right an id with a stray colon or a leading zero, and flags what is not an id at all', () => {
    expect(readEvidence(['D:11:26'])).toEqual({ ids: ['D11:26'], malformed: false });
    expect(readEvidence(['D30:05'])).toEqual({ ids: ['D30:5'], malformed: false });
    expect(readEvidence(['D1:3', 'D', 'D1:5'])).toEqual({ ids: ['D1:3', 'D1:5'], malformed: true });
    expect(readEvidence('none')).toEqual({ ids: [], malformed: true });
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
        { question: 'Has evidence that cannot be read', answer: 'x', evidence: ['D1:1', 'D'], category: 4 },
      ],
      // Statements about each speaker, by session, each with the turn or turns it was taken from.
      // The second session is filed first here, as the sessions themselves are above.
      observation: {
        session_2_observation: {
          Ben: [
            ['Ben adopted a grey cat.', ['D2:1']],
            ['Ben has a sofa.', 'D2:1'],
            ['Cites a turn that is not there.', 'D7:7'],
            // Not a statement with its turns: a bare string, and an entry whose first part is no text.
            'a stray line',
            [42, 'D2:1'],
          ],
          Ada: 'not a list',
        },
        session_1_observation: {
          Ada: [
            ['Ada moved to Porto.', 'D1:1'],
            ['Ada and Ben talked about Porto.', ['D1:1', 'D1:2']],
          ],
          Ben: [],
        },
        not_a_session: { Ada: [['Ignored.', 'D1:1']] },
      },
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
        answer: 'Porto',
      },
      {
        id: 'made-up#2',
        conversation: 'made-up',
        text: 'What did Ben adopt?',
        category: 1,
        evidence: ['D2:1'],
        answer: 'a cat',
      },
    ]);
    // An answer that is a number is kept as text, and a question without one has an empty answer.
    const numbered = parseLocomo([
      {
        sample_id: 'n',
        conversation: { session_1: [{ speaker: 'Ada', dia_id: 'D1:1', text: 'It was 2019.' }] },
        qa: [
          { question: 'Which year?', answer: 2019, evidence: ['D1:1'], category: 2 },
          { question: 'And then?', evidence: ['D1:1'], category: 2 },
        ],
      },
    ]);
    expect(numbered.conversations[0]?.questions.map((question) => question.answer)).toEqual(['2019', '']);
    expect(excluded).toEqual({ noEvidence: 1, unknownEvidence: 1, malformedEvidence: 1 });
  });

  it('notes which turns the observations of the dataset cite, in the order of the conversation', () => {
    const { conversations } = parseLocomo(raw);
    // The question in D1:2 is cited by nothing; the turn that is not there is ignored.
    expect(conversations[0]?.observed).toEqual(['D1:1', 'D1:2', 'D2:1']);
    expect(parseLocomo([{ sample_id: 'bare', conversation: {} }]).conversations[0]?.observed).toEqual([]);
    expect(
      parseLocomo([
        { sample_id: 'odd', conversation: {}, observation: { session_1_observation: null, x: 3 } },
      ]).conversations[0]?.observed,
    ).toEqual([]);
  });

  it('reads the observations as statements, each with the turns it was taken from', () => {
    const [conversation] = parseLocomo(raw).conversations;
    expect(conversation?.statements).toEqual([
      {
        id: 'S1:1',
        index: 0,
        session: 1,
        speaker: 'Ada',
        text: 'Ada moved to Porto.',
        time: Date.UTC(2024, 2, 1, 9),
        turns: ['D1:1'],
      },
      // One statement can stand for several turns.
      {
        id: 'S1:2',
        index: 1,
        session: 1,
        speaker: 'Ada',
        text: 'Ada and Ben talked about Porto.',
        time: Date.UTC(2024, 2, 1, 9),
        turns: ['D1:1', 'D1:2'],
      },
      {
        id: 'S2:3',
        index: 2,
        session: 2,
        speaker: 'Ben',
        text: 'Ben adopted a grey cat.',
        time: Date.UTC(2024, 2, 2, 9),
        turns: ['D2:1'],
      },
      {
        id: 'S2:4',
        index: 3,
        session: 2,
        speaker: 'Ben',
        text: 'Ben has a sofa.',
        time: Date.UTC(2024, 2, 2, 9),
        turns: ['D2:1'],
      },
      // A statement that cites a turn the conversation does not have is kept, and stands for nothing.
      {
        id: 'S2:5',
        index: 4,
        session: 2,
        speaker: 'Ben',
        text: 'Cites a turn that is not there.',
        time: Date.UTC(2024, 2, 2, 9),
        turns: [],
      },
    ]);
  });

  it('refuses a file that is not a list of conversations', () => {
    expect(() => parseLocomo({})).toThrow('expected a list of conversations');
  });
});

const conversation: Conversation = {
  id: 'c',
  questions: [],
  statements: [],
  observed: [],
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
const ask = (text: string): Question => ({
  id: 'q',
  conversation: 'c',
  text,
  category: 4,
  evidence: [],
  answer: '',
});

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

  it('puts a score on a common footing: mean 0 and spread 1 over the turns', () => {
    const z = standardised([1, 2, 3, 6]);
    expect(z.reduce((sum, value) => sum + value, 0)).toBeCloseTo(0);
    expect(Math.sqrt(z.reduce((sum, value) => sum + value ** 2, 0) / z.length)).toBeCloseTo(1);
    // The order and the relative gaps are kept.
    expect((z[3] as number) - (z[2] as number)).toBeCloseTo(3 * ((z[1] as number) - (z[0] as number)));
    // A score that says the same of every turn says nothing, and does not divide by zero.
    expect(standardised([4, 4, 4])).toEqual([0, 0, 0]);
    expect(standardised([])).toEqual([]);
  });

  it('adds the standardised scores of word matching and of an embedder, with equal weights', async () => {
    const turns = ['alpha beta', 'gamma delta', 'alpha gamma', 'epsilon'];
    const made: Conversation = {
      id: 'm',
      questions: [],
      statements: [],
      observed: [],
      turns: turns.map((text, index) => ({ id: `T${index}`, index, session: 1, speaker: '', text, time: 0 })),
    };
    // An embedder that only knows how far a text is along one axis: the question is nearest to the last turn.
    const position: Record<string, number[]> = {
      'alpha beta': [1, 0],
      'gamma delta': [0.8, 0.6],
      'alpha gamma': [0.6, 0.8],
      epsilon: [0, 1],
      'alpha?': [0, 1],
    };
    const along = {
      embed: async (texts: readonly string[]) => texts.map((text) => position[text] ?? [0, 0]),
    };
    const find = await scoresAdded('test', '', along).prepare(made);
    const ranking = await find({
      id: 'q',
      conversation: 'm',
      text: 'alpha?',
      category: 4,
      evidence: [],
      answer: '',
    });

    // By hand: the word "alpha" is in turns 0 and 2; the embedder prefers turn 3, then 2, 1, 0.
    const words = standardised(
      bm25Scores(
        turns.map((text) => text.split(' ')),
        ['alpha'],
      ),
    );
    const meaning = standardised([0, 0.6, 0.8, 1]);
    const sums = words.map((value, index) => value + (meaning[index] as number));
    const expected = [0, 1, 2, 3]
      .sort((a, b) => (sums[b] as number) - (sums[a] as number))
      .map((index) => `T${index}`);
    expect(ranking).toEqual(expected);
    // Turn 2 has the word and is near in meaning, so it leads; neither method alone puts turn 0 or turn 3 second.
    expect(ranking[0]).toBe('T2');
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

  it('asks the same of units that stand for turns: are the answering turns behind the top units?', () => {
    const covers = new Map([
      ['s1', ['a']],
      ['s2', ['b', 'c']],
      ['s3', []],
      ['s4', ['d']],
    ]);
    const ranking = ['s3', 's2', 's1', 's4'];
    // The first unit stands for nothing; the second for two turns at once.
    expect(outcomeAtCovering(ranking, covers, ['b'], 1)).toEqual({ any: false, all: false });
    expect(outcomeAtCovering(ranking, covers, ['b', 'c'], 2)).toEqual({ any: true, all: true });
    expect(outcomeAtCovering(ranking, covers, ['a', 'b'], 2)).toEqual({ any: true, all: false });
    expect(outcomeAtCovering(ranking, covers, ['a', 'b'], 3)).toEqual({ any: true, all: true });
    // A turn no unit stands for can never be reached, and a unit the map does not know stands for nothing.
    expect(outcomeAtCovering(ranking, covers, ['z'], 4)).toEqual({ any: false, all: false });
    expect(outcomeAtCovering(['unknown'], covers, ['a'], 1)).toEqual({ any: false, all: false });
    expect(outcomeAtCovering(ranking, covers, [], 4)).toEqual({ any: false, all: false });
  });

  it('finds the fewest units that between them stand for all the answering turns', () => {
    const covers = new Map([
      ['s1', ['a']],
      ['s2', ['b', 'c']],
      ['s3', ['a', 'b']],
      ['s4', ['c']],
      ['s5', []],
    ]);
    expect(fewestToCover(covers, ['a'])).toBe(1);
    expect(fewestToCover(covers, ['b', 'c'])).toBe(1);
    // No single unit has all three; s1 with s2 does, and so does s3 with s4.
    expect(fewestToCover(covers, ['a', 'b', 'c'])).toBe(2);
    // One turn of the evidence that nothing stands for is enough to make it unreachable.
    expect(fewestToCover(covers, ['a', 'z'])).toBe(Number.POSITIVE_INFINITY);
    expect(fewestToCover(covers, [])).toBe(Number.POSITIVE_INFINITY);
    expect(fewestToCover(new Map(), ['a'])).toBe(Number.POSITIVE_INFINITY);
    // A turn named twice in the evidence is one turn.
    expect(fewestToCover(covers, ['a', 'a'])).toBe(1);
    // More turns of evidence than a machine word has bits.
    const many = Array.from({ length: 40 }, (_, index) => `t${index}`);
    const halves = new Map([
      ['first', many.slice(0, 20)],
      ['second', many.slice(20)],
      ['one', ['t3']],
    ]);
    expect(fewestToCover(halves, many)).toBe(2);
    // The usual shape, a unit of its own for every turn: all of them are needed, and it is found at once.
    const each = new Map(many.map((turn, index) => [`s${index}`, [turn]]));
    expect(fewestToCover(each, many)).toBe(40);
    // A unit whose turns another has too does not count.
    expect(fewestToCover(new Map([...each, ['both', ['t0', 't1']]]), many)).toBe(39);
    // Overlapping units: the first and the last of the three cover all four turns between them.
    const chain = new Map([
      ['x', ['a', 'b']],
      ['y', ['b', 'c']],
      ['z', ['c', 'd']],
    ]);
    expect(fewestToCover(chain, ['a', 'b', 'c', 'd'])).toBe(2);
  });

  it('asks, without a list of answering turns, whether the words of the answer are in the top texts', () => {
    const wordsOf = new Map([
      ['a', new Set(['moved', 'porto', 'spring'])],
      ['b', new Set(['grey', 'cat'])],
      ['c', new Set(['cat', 'miso'])],
    ]);
    const ranking = ['a', 'b', 'c'];
    expect(wordsAt(ranking, wordsOf, ['porto'], 1)).toBe(true);
    // The words may be spread over several of the top texts, but all of them have to be there.
    expect(wordsAt(ranking, wordsOf, ['grey', 'miso'], 2)).toBe(false);
    expect(wordsAt(ranking, wordsOf, ['grey', 'miso'], 3)).toBe(true);
    expect(wordsAt(ranking, wordsOf, ['lisbon'], 3)).toBe(false);
    // Nothing to look for is not a success, and a unit without a text holds no word.
    expect(wordsAt(ranking, wordsOf, [], 3)).toBe(false);
    expect(wordsAt(['unknown'], wordsOf, ['porto'], 1)).toBe(false);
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

  it("knows Student's t: wide for few conversations, close to 1.96 for many", () => {
    expect(tQuantile(9)).toBe(2.262);
    expect(tQuantile(1)).toBe(12.706);
    expect(tQuantile(30)).toBe(2.042);
    expect(tQuantile(1000)).toBeCloseTo(1.96, 2);
    expect(tQuantile(0)).toBeNaN();
  });

  it('puts an interval around the mean from how the conversations differ', () => {
    // Three conversations of four questions with 3, 2 and 2 right: mean 7/12.
    const values = [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0];
    const interval = clusterInterval(values, groups([4, 4, 4]));
    expect(interval.mean).toBeCloseTo(7 / 12);
    // By hand: the sums differ from mean x 4 by 2/3, -1/3 and -1/3; variance (3/2)(2/3)/144; t(2) = 4.303.
    const half = 4.303 * Math.sqrt(((3 / 2) * (2 / 3)) / 144);
    expect(interval.low).toBeCloseTo(7 / 12 - half);
    expect(interval.high).toBeCloseTo(7 / 12 + half);
  });

  it('is wide when the answers go together within a conversation, and has no width when every conversation agrees', () => {
    // The same sixty answers, half of them right. Clustered: each conversation is all right or all wrong.
    const clustered = Array.from({ length: 60 }, (_, index) => (Math.floor(index / 10) % 2 === 0 ? 1 : 0));
    const spread = Array.from({ length: 60 }, (_, index) => index % 2);
    const tens = groups([10, 10, 10, 10, 10, 10]);
    const width = (values: number[]) => {
      const interval = clusterInterval(values, tens);
      return interval.high - interval.low;
    };
    expect(width(spread)).toBeCloseTo(0);
    expect(width(clustered)).toBeGreaterThan(0.8);
  });

  it('weights conversations by how many questions they have', () => {
    // One conversation with nine questions, all right; one with a single question, wrong.
    const interval = clusterInterval([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], groups([9, 1]));
    expect(interval.mean).toBeCloseTo(0.9);
  });

  it('gives no interval for a single conversation, rather than a falsely narrow one', () => {
    for (const interval of [
      clusterInterval([1, 0, 1], ['only', 'only', 'only']),
      clusterBootstrap([1, 0, 1], ['only', 'only', 'only']),
    ]) {
      expect(interval.mean).toBeCloseTo(2 / 3);
      expect(interval.low).toBeNaN();
      expect(interval.high).toBeNaN();
    }
  });

  it('the bootstrap, kept for comparison, is the same every time for the same seed and narrower than the t interval', () => {
    const values = [1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1];
    const fours = groups([4, 4, 4, 4]);
    const bootstrap = clusterBootstrap(values, fours, { seed: 3 });
    expect(clusterBootstrap(values, fours, { seed: 3 })).toEqual(bootstrap);
    expect(bootstrap.low).toBeLessThanOrEqual(bootstrap.mean);
    expect(bootstrap.high).toBeGreaterThanOrEqual(bootstrap.mean);
    const used = clusterInterval(values, fours);
    expect(bootstrap.high - bootstrap.low).toBeLessThan(used.high - used.low);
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

  it('does not call a difference established when the conversations disagree about it', () => {
    // a gains two questions in one conversation and loses one in each of the other two.
    const b = [0, 0, 1, 1, 1, 1];
    const a = [1, 1, 0, 1, 0, 1];
    const difference = pairedDifference(a, b, groups([2, 2, 2]));
    expect(difference.mean).toBeCloseTo(0);
    expect(difference.low).toBeLessThan(0);
    expect(difference.high).toBeGreaterThan(0);
  });
});
