/**
 * Runs the retrieval benchmark and writes `RESULTS.md`. Run it with `pnpm benchmark` after
 * `pnpm fetch-model` and `pnpm fetch-benchmark-data`.
 *
 * Everything is deterministic: the same data, model and code give the same file, byte for
 * byte. CI runs this script and fails if the committed results differ from what it produces.
 */
import { execFileSync } from 'node:child_process';
import { readFile, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { type Embedder, HashingEmbedder, tokenize } from '@privatmemo/core';
import { loadLocalEncoder } from '../calibration/loadModel';
import { SENTENCE_MODEL } from '../src/embedding/model';
import { CATEGORIES, type Category, type Conversation, parseLocomo, type Question } from './locomo';
import {
  clusterBootstrap,
  clusterInterval,
  fewestToCover,
  type Interval,
  outcomeAt,
  outcomeAtCovering,
  pairedDifference,
  reciprocalRank,
} from './metrics';
import { MAIN, presented, VARIANTS, type Variant } from './presentation';
import { bm25, dense, engineScore, hybrid, type Retriever, recentWindow, scoresAdded } from './retrievers';

/** The app itself puts at most four memories into a prompt, so 4 is the cut closest to how it is used. */
const APP_CUT = 4;
const CUTS = [1, APP_CUT, 10, 20, 50] as const;
/** The cut the main table uses. */
const HEADLINE_CUT = 10;
const SEEDS = [1, 2, 3, 4, 5];
const BASELINE = 'BM25';
const ADDED = 'BM25 + sentence model, scores added';

const manifest = JSON.parse(await readFile(new URL('./data.manifest.json', import.meta.url), 'utf8')) as {
  title: string;
  authors: string;
  homepage: string;
  licence: string;
  revision: string;
  files: { path: string }[];
};
const raw = JSON.parse(
  await readFile(new URL(`./data/locomo/${manifest.files[0]?.path}`, import.meta.url), 'utf8').catch(() => {
    throw new Error('The benchmark data is not downloaded. Run `pnpm fetch-benchmark-data` first.');
  }),
);
const { conversations, excluded } = parseLocomo(raw);

/** Embeds each text once, however many methods ask for it. */
function remembering(embedder: Pick<Embedder, 'embed'>): Pick<Embedder, 'embed'> {
  const known = new Map<string, number[]>();
  return {
    async embed(texts) {
      const missing = [...new Set(texts.filter((text) => !known.has(text)))];
      const vectors = missing.length > 0 ? await embedder.embed(missing) : [];
      for (const [index, text] of missing.entries()) known.set(text, vectors[index] ?? []);
      return texts.map((text) => known.get(text) ?? []);
    },
  };
}

const hashing = new HashingEmbedder();
const model = remembering(await loadLocalEncoder());
const byModel = dense(
  'Sentence model',
  `Nearest turns by cosine similarity with ${SENTENCE_MODEL.name}, the model the app runs in the browser.`,
  model,
);

const retrievers: Retriever[] = [
  recentWindow,
  dense(
    'Word hashing',
    `Nearest turns by cosine similarity with the app's fallback embedder (\`${hashing.id}\`).`,
    remembering(hashing),
  ),
  bm25,
  byModel,
  engineScore(
    'Sentence model, with recency',
    "The app's own ranking formula on raw turns: 0.5 × relevance + 0.2 × recency + 0.3 × importance, with the same importance for every turn.",
    model,
  ),
  hybrid(
    'BM25 + sentence model',
    'The two rankings combined by reciprocal rank fusion (k = 60).',
    bm25,
    byModel,
  ),
  scoresAdded(
    ADDED,
    'The two scores, each standardised over the turns of the conversation, added with equal weights. Nothing is fitted.',
    model,
  ),
];

interface Scored {
  question: Question;
  any: Record<number, boolean>;
  all: Record<number, boolean>;
  reciprocalRank: number;
}

const keyOf = (variant: Variant, name: string) => `${variant}/${name}`;
const results = new Map<string, Scored[]>();

/** Runs one method on one conversation, presented one way, and scores every question about it. */
async function evaluate(
  variant: (typeof VARIANTS)[number],
  conversation: Conversation,
  retriever: Retriever,
) {
  const ask = await retriever.prepare(presented(conversation, variant.render));
  const scoredQuestions = results.get(keyOf(variant.key, retriever.name)) ?? [];
  results.set(keyOf(variant.key, retriever.name), scoredQuestions);
  for (const question of conversation.questions) {
    const ranking = await ask(question);
    const scored: Scored = {
      question,
      any: {},
      all: {},
      reciprocalRank: reciprocalRank(ranking, question.evidence),
    };
    for (const k of CUTS) {
      const outcome = outcomeAt(ranking, question.evidence, k);
      scored.any[k] = outcome.any;
      scored.all[k] = outcome.all;
    }
    scoredQuestions.push(scored);
  }
}

for (const variant of VARIANTS) {
  for (const conversation of conversations) {
    for (const retriever of retrievers) await evaluate(variant, conversation, retriever);
  }
}

// A second unit of retrieval: the statements the dataset's own extractor made of each
// conversation. A statement is written in the third person and names who it is about, so it is
// searched as it is. It stands for the turns it was taken from, and those are what is scored.
const statementResults = new Map<string, Scored[]>();
/** For each question, the fewest statements that between them stand for all its evidence. */
const fewest = new Map<string, number>();
for (const conversation of conversations) {
  const asUnits: Conversation = {
    ...conversation,
    turns: conversation.statements.map(({ id, index, session, speaker, text, time }) => ({
      id,
      index,
      session,
      speaker,
      text,
      time,
    })),
  };
  const covers = new Map(conversation.statements.map((statement) => [statement.id, statement.turns]));
  for (const question of conversation.questions) {
    fewest.set(question.id, fewestToCover(covers, question.evidence));
  }
  for (const retriever of retrievers) {
    const ask = await retriever.prepare(asUnits);
    const scoredQuestions = statementResults.get(retriever.name) ?? [];
    statementResults.set(retriever.name, scoredQuestions);
    for (const question of conversation.questions) {
      const ranking = await ask(question);
      const wanted = new Set(question.evidence);
      const first = ranking.findIndex((id) => (covers.get(id) ?? []).some((turn) => wanted.has(turn)));
      const scored: Scored = {
        question,
        any: {},
        all: {},
        reciprocalRank: first === -1 ? 0 : 1 / (first + 1),
      };
      for (const k of CUTS) {
        const outcome = outcomeAtCovering(ranking, covers, question.evidence, k);
        scored.any[k] = outcome.any;
        scored.all[k] = outcome.all;
      }
      scoredQuestions.push(scored);
    }
  }
}

// ------------------------------------------------------------------------------------ report

const f3 = (value: number) => value.toFixed(3);
const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
/** A share with its interval. A share cannot be below 0% or above 100%, so the ends are kept inside. */
const withInterval = (interval: Interval) =>
  `${pct(interval.mean)} (${pct(Math.max(0, interval.low))} to ${pct(Math.min(1, interval.high))})`;
const points = (value: number) => `${value >= 0 ? '+' : ''}${(value * 100).toFixed(1)}`;
const signed = (interval: Interval) =>
  `${points(interval.mean)} (${points(interval.low)} to ${points(interval.high)})`;
const verdict = (difference: Interval) =>
  difference.low > 0 ? 'better' : difference.high < 0 ? 'worse' : 'no';
const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `| ${head.map(() => '---').join(' | ')} |`,
    ...rows.map((row) => `| ${row.join(' | ')} |`),
  ].join('\n');

const answerable = (scored: Scored) => scored.question.category !== 5;
const select = (name: string, keep: (scored: Scored) => boolean, variant: Variant = MAIN) =>
  (results.get(keyOf(variant, name)) ?? []).filter(keep);
const conversationsOf = (rows: readonly Scored[]) => rows.map((scored) => scored.question.conversation);
const interval = (rows: readonly Scored[], value: (scored: Scored) => number) =>
  clusterInterval(rows.map(value), conversationsOf(rows));
const allAt = (k: number) => (scored: Scored) => (scored.all[k] ? 1 : 0);
const anyAt = (k: number) => (scored: Scored) => (scored.any[k] ? 1 : 0);
/** One method against the baseline on the same questions, at one cut. */
const againstBaseline = (name: string, k: number, variant: Variant = MAIN) => {
  const rows = select(name, answerable, variant);
  return pairedDifference(
    rows.map(allAt(k)),
    select(BASELINE, answerable, variant).map(allAt(k)),
    conversationsOf(rows),
  );
};

const lines: string[] = [];
const say = (...blocks: string[]) => {
  for (const block of blocks) lines.push(block, '');
};

const everyQuestion = conversations.flatMap((conversation) => conversation.questions);
const answerableQuestions = everyQuestion.filter((question) => question.category !== 5);
const turns = conversations.reduce((sum, conversation) => sum + conversation.turns.length, 0);
const others = retrievers.filter((retriever) => retriever.name !== BASELINE);

say('# Retrieval benchmark: results', '<!-- Generated by `pnpm benchmark`. Edit run.ts, not this file. -->');
say(
  'How well do the retrieval methods available to the app find the turns of a long conversation that hold the answer to a question? This is measured on a public dataset, against the standard baseline, and reported whichever way it comes out.',
);
say(
  '## Read this first',
  [
    "- **This measures retrieval over raw conversation turns, and in a section of its own over statements extracted from them.** The app stores short statements that a language model extracts from messages, not the messages themselves. The statements searched here are the ones the dataset comes with, not the app's: the app's own extractor needs a model provider that this run does not use. Whether a model then answers correctly from what was found is not measured either. Both are later steps.",
    '- **The conversations are between two people**, not between a person and an assistant, so they are longer and more balanced than what the app sees.',
    `- **Ten conversations.** The ${answerableQuestions.length} questions are not independent: questions about one conversation tend to succeed or fail together. The intervals below are 95% intervals that take the ten conversations as the units, which is why they are wide.`,
    '- **One thing was chosen after seeing results on this data:** each turn is searched with the name of its speaker in front. A section below says why and shows both ways. With the bare text the sentence model does worse against BM25, not better.',
    '- Apart from that the methods are not tuned on this data. BM25 and the fusion use textbook settings; the sentence model and the hashing embedder are used exactly as the app uses them.',
  ].join('\n'),
);
say(
  '## Setup',
  table(
    ['', ''],
    [
      [
        'Dataset',
        `[${manifest.title}](${manifest.homepage}), ${manifest.authors}. Licence ${manifest.licence}. Revision \`${manifest.revision.slice(0, 12)}\`, downloaded and checked by \`pnpm fetch-benchmark-data\`; not part of this repository.`,
      ],
      [
        'Conversations',
        `${conversations.length}, with ${turns} turns in total (${Math.round(turns / conversations.length)} on average)`,
      ],
      [
        'Questions',
        `${everyQuestion.length} used. Left out: ${excluded.noEvidence} that name no turn as evidence, ${excluded.unknownEvidence} that name a turn the conversation does not have, ${excluded.malformedEvidence} whose evidence cannot be read.`,
      ],
      [
        'Unit of retrieval',
        'One turn, with the name of the speaker in front of it ("Ada: I joined a choir yesterday"). A picture shared in a turn is represented by its caption, as the dataset provides it.',
      ],
      [
        'Intervals',
        `95%, from how the ${conversations.length} conversations differ: Student's t with ${conversations.length - 1} degrees of freedom on a ratio of sums over conversations. A bootstrap over conversations is shown for comparison at the end.`,
      ],
    ],
  ),
);
say(
  'The questions by kind, as the dataset labels them:',
  table(
    ['Kind', 'Questions', 'Turns that hold the answer, on average'],
    (Object.keys(CATEGORIES).map(Number) as Category[]).map((category) => {
      const questions = everyQuestion.filter((question) => question.category === category);
      const evidence = questions.reduce((sum, question) => sum + question.evidence.length, 0);
      return [
        CATEGORIES[category],
        String(questions.length),
        (evidence / Math.max(1, questions.length)).toFixed(2),
      ];
    }),
  ),
  'Trick questions ask about something that did not happen. They are reported separately at the end, since finding "the evidence" means something different for them.',
);

say(
  '## The methods',
  table(
    ['Method', 'What it is'],
    retrievers.map((retriever) => [retriever.name, retriever.description]),
  ),
);

say(
  `## Results on the ${answerableQuestions.length} answerable questions`,
  'A question counts as answered at k when **all** the turns that hold its answer are among the top k. "Any" is the weaker reading: at least one of them is.',
);
say(
  table(
    ['Method', `All in top ${HEADLINE_CUT}`, `Any in top ${HEADLINE_CUT}`, 'Mean reciprocal rank'],
    retrievers.map((retriever) => {
      const rows = select(retriever.name, answerable);
      return [
        retriever.name,
        withInterval(interval(rows, allAt(HEADLINE_CUT))),
        withInterval(interval(rows, anyAt(HEADLINE_CUT))),
        f3(interval(rows, (scored) => scored.reciprocalRank).mean),
      ];
    }),
  ),
);
const ceiling = (k: number) =>
  answerableQuestions.filter((question) => question.evidence.length <= k).length / answerableQuestions.length;
say(
  `At each cut (all turns that hold the answer in the top k). The app itself uses the top ${APP_CUT}.`,
  table(
    ['Method', ...CUTS.map((k) => `k = ${k}`)],
    [
      ...retrievers.map((retriever) => {
        const rows = select(retriever.name, answerable);
        return [retriever.name, ...CUTS.map((k) => pct(interval(rows, allAt(k)).mean))];
      }),
      ['*The most any method could reach*', ...CUTS.map((k) => `*${pct(ceiling(k))}*`)],
    ],
  ),
  'The last row is the share of questions that have no more than k turns of evidence. A question with more cannot be answered at that cut by any method, so the first columns are low by construction for questions that need several turns.',
);

say(
  `## Against ${BASELINE}`,
  `The difference to ${BASELINE} in percentage points, on the same questions, for "all in top k". The difference is taken question by question before the interval is computed, so these intervals are much narrower than the ones above would suggest. A difference whose interval includes zero is not established by this data.`,
  table(
    ['Method', ...CUTS.map((k) => `k = ${k}`)],
    others.map((retriever) => [
      retriever.name,
      ...CUTS.map((k) => signed(againstBaseline(retriever.name, k))),
    ]),
  ),
  `Which of these are established, by cut:`,
  table(
    ['Method', ...CUTS.map((k) => `k = ${k}`)],
    others.map((retriever) => [
      retriever.name,
      ...CUTS.map((k) => verdict(againstBaseline(retriever.name, k))),
    ]),
  ),
);

say(
  '## Why the speaker is part of the turn',
  `The first run of this benchmark searched the bare text of each turn, and the sentence model did no better than word hashing. Looking at what it retrieved showed why. A question names a person, as in "When did Ada join the choir?". The turn that answers it is in the first person and does not: "I joined a choir yesterday". The model was drawn to turns in which the other person addresses Ada by name. (These two sentences are made up to show the pattern; they are not from the dataset.) Putting the speaker in front of each turn is the usual way to index a dialogue, the dataset's own retrieval code does it, and it is what the tables above use. Both are shown here, for "all in top ${HEADLINE_CUT}", so the size of the effect is on record. The choice was made after seeing results on this same data, which is one more reason to read the numbers as a comparison of methods and not as a score.`,
  table(
    [
      'Method',
      ...VARIANTS.map((variant) => variant.label),
      'Effect of the speaker',
      ...VARIANTS.map((variant) => `Against ${BASELINE}, ${variant.label.toLowerCase()}`),
    ],
    retrievers.map((retriever) => {
      const [withSpeaker = [], textOnly = []] = VARIANTS.map((variant) =>
        select(retriever.name, answerable, variant.key),
      );
      return [
        retriever.name,
        pct(interval(withSpeaker, allAt(HEADLINE_CUT)).mean),
        pct(interval(textOnly, allAt(HEADLINE_CUT)).mean),
        signed(
          pairedDifference(
            withSpeaker.map(allAt(HEADLINE_CUT)),
            textOnly.map(allAt(HEADLINE_CUT)),
            conversationsOf(withSpeaker),
          ),
        ),
        ...VARIANTS.map((variant) =>
          retriever.name === BASELINE
            ? ''
            : signed(againstBaseline(retriever.name, HEADLINE_CUT, variant.key)),
        ),
      ];
    }),
  ),
);

say(
  '## By kind of question',
  `All turns that hold the answer in the top ${HEADLINE_CUT}. No intervals are given here: the smallest group has ${everyQuestion.filter((question) => question.category === 3).length} questions, so a single question moves its figure by about a percentage point.`,
  table(
    ['Method', ...([1, 2, 3, 4] as Category[]).map((category) => CATEGORIES[category])],
    retrievers.map((retriever) => [
      retriever.name,
      ...([1, 2, 3, 4] as Category[]).map((category) =>
        pct(
          interval(
            select(retriever.name, (scored) => scored.question.category === category),
            allAt(HEADLINE_CUT),
          ).mean,
        ),
      ),
    ]),
  ),
);

say(
  '## Trick questions',
  `The ${everyQuestion.length - answerableQuestions.length} questions about something that did not happen. The dataset still names turns for them: the ones a careless reader would be misled by. Finding those turns is not success, and not finding them is not failure, so these numbers are given for completeness only.`,
  table(
    ['Method', `Any in top ${HEADLINE_CUT}`],
    retrievers.map((retriever) => [
      retriever.name,
      pct(
        interval(
          select(retriever.name, (scored) => !answerable(scored)),
          anyAt(HEADLINE_CUT),
        ).mean,
      ),
    ]),
  ),
);

// Statements against turns.
const statementsOf = (name: string) => (statementResults.get(name) ?? []).filter(answerable);
const statementCount = conversations.reduce((sum, conversation) => sum + conversation.statements.length, 0);
const wordsEach = (texts: readonly string[]) =>
  texts.reduce((sum, text) => sum + text.trim().split(/\s+/).length, 0) / Math.max(1, texts.length);
const statementWords = wordsEach(
  conversations.flatMap((c) => c.statements.map((statement) => statement.text)),
);
const turnWords = wordsEach(conversations.flatMap((c) => c.turns.map((turn) => turn.text)));
/** The share of answerable questions that k statements could answer at all. */
const reachable = (k: number) =>
  answerableQuestions.filter((question) => (fewest.get(question.id) ?? Number.POSITIVE_INFINITY) <= k)
    .length / answerableQuestions.length;
const extracted = reachable(Number.MAX_SAFE_INTEGER);
/** One method searching statements against the same method searching turns, on the same questions. */
const againstTurns = (name: string, k: number) => {
  const rows = statementsOf(name);
  return pairedDifference(rows.map(allAt(k)), select(name, answerable).map(allAt(k)), conversationsOf(rows));
};
/** One method against the baseline, both searching statements. */
const againstBaselineOnStatements = (name: string, k: number) => {
  const rows = statementsOf(name);
  return pairedDifference(rows.map(allAt(k)), statementsOf(BASELINE).map(allAt(k)), conversationsOf(rows));
};
/** One method against the sentence model, which is what the app searches its memories with, both searching statements. */
const MODEL = 'Sentence model';
const againstModelOnStatements = (name: string, k: number) => {
  const rows = statementsOf(name);
  return pairedDifference(rows.map(allAt(k)), statementsOf(MODEL).map(allAt(k)), conversationsOf(rows));
};
say(
  '## Searching extracted statements instead of turns',
  `The app does not search what was said. It searches short statements that a language model extracted from it. The dataset has something of that kind: ${statementCount} statements about the speakers, written by a language model from each session, each naming the turn it was taken from. That is ${(statementCount / conversations.length).toFixed(0)} per conversation, of ${statementWords.toFixed(0)} words each on average, where a turn has ${turnWords.toFixed(0)}. This section searches those statements with the same methods. They are the dataset's, not the app's: the app's own extractor needs a model provider and was not run.`,
  'A statement is searched as it is written, in the third person and with the name of the person it is about. A question counts as answered at k when all the turns that hold its answer are among the turns the top k statements were taken from.',
  `Extraction loses something before any search starts. For ${pct(extracted)} of the answerable questions every turn that holds the answer was made into a statement. For the rest no ranking of statements can succeed. They count as failures here, because that loss is part of what searching statements costs. The last row says how many questions could be answered at each cut at all.`,
  table(
    ['Method', ...CUTS.map((k) => `k = ${k}`)],
    [
      ...retrievers.map((retriever) => [
        retriever.name,
        ...CUTS.map((k) => pct(interval(statementsOf(retriever.name), allAt(k)).mean)),
      ]),
      ['*The most any method could reach*', ...CUTS.map((k) => `*${pct(reachable(k))}*`)],
    ],
  ),
  `With intervals, at the top ${APP_CUT} and the top ${HEADLINE_CUT}:`,
  table(
    ['Method', `k = ${APP_CUT}`, `k = ${HEADLINE_CUT}`],
    retrievers.map((retriever) => [
      retriever.name,
      withInterval(interval(statementsOf(retriever.name), allAt(APP_CUT))),
      withInterval(interval(statementsOf(retriever.name), allAt(HEADLINE_CUT))),
    ]),
  ),
  'Against the same method searching turns, in percentage points on the same questions. Above zero, the statements find more.',
  table(
    ['Method', `k = ${APP_CUT}`, 'Established?', `k = ${HEADLINE_CUT}`, 'Established?'],
    retrievers.map((retriever) => [
      retriever.name,
      ...[APP_CUT, HEADLINE_CUT].flatMap((k) => {
        const difference = againstTurns(retriever.name, k);
        return [signed(difference), verdict(difference)];
      }),
    ]),
  ),
  `Against ${BASELINE}, both searching statements:`,
  table(
    ['Method', ...CUTS.map((k) => `k = ${k}`)],
    others.map((retriever) => [
      retriever.name,
      ...CUTS.map((k) => signed(againstBaselineOnStatements(retriever.name, k))),
    ]),
  ),
  'Which of these are established, by cut:',
  table(
    ['Method', ...CUTS.map((k) => `k = ${k}`)],
    others.map((retriever) => [
      retriever.name,
      ...CUTS.map((k) => verdict(againstBaselineOnStatements(retriever.name, k))),
    ]),
  ),
  `The app searches its memories with the sentence model alone. Against that, both searching statements, with what is established after each difference:`,
  table(
    ['Method', ...CUTS.map((k) => `k = ${k}`)],
    [BASELINE, 'BM25 + sentence model', ADDED].map((name) => [
      name,
      ...CUTS.map((k) => {
        const difference = againstModelOnStatements(name, k);
        return `${signed(difference)}, ${verdict(difference)}`;
      }),
    ]),
  ),
);

// The bootstrap, for comparison with the intervals used above.
const bootstraps = retrievers.map((retriever) => {
  const rows = select(retriever.name, answerable);
  const runs = SEEDS.map((seed) =>
    clusterBootstrap(rows.map(allAt(HEADLINE_CUT)), conversationsOf(rows), { seed }),
  );
  const spread = (pick: (run: Interval) => number) =>
    Math.max(...runs.map(pick)) - Math.min(...runs.map(pick));
  const used = interval(rows, allAt(HEADLINE_CUT));
  const first = runs[0] as Interval;
  return {
    name: retriever.name,
    used,
    first,
    spread: Math.max(
      spread((run) => run.low),
      spread((run) => run.high),
    ),
    ratio: (first.high - first.low) / (used.high - used.low),
  };
});
const ratios = bootstraps.map((entry) => entry.ratio).filter(Number.isFinite);
say(
  '## The intervals, and a bootstrap for comparison',
  `The more common way to get an interval here is a bootstrap that resamples whole conversations. With only ten of them that interval is known to come out too narrow, which is why the tables above use Student's t instead. For "all in top ${HEADLINE_CUT}", side by side:`,
  table(
    ['Method', 'Interval used above', `Bootstrap (2000 resamples, seed ${SEEDS[0]})`],
    bootstraps.map((entry) => [
      entry.name,
      `${pct(Math.max(0, entry.used.low))} to ${pct(Math.min(1, entry.used.high))}`,
      `${pct(entry.first.low)} to ${pct(entry.first.high)}`,
    ]),
  ),
  `The bootstrap intervals are between ${Math.min(...ratios).toFixed(2)} and ${Math.max(...ratios).toFixed(2)} times as wide as the ones used. The bootstrap draws at random: repeated with seeds ${SEEDS.join(', ')}, the ends of the intervals in this table move by at most ${(Math.max(...bootstraps.map((entry) => entry.spread)) * 100).toFixed(1)} percentage points. The methods themselves, and the intervals used above, involve no randomness.`,
);

// How much of a question's wording is in the turns that answer it.
const overlap = conversations.flatMap((conversation) => {
  const text = new Map(conversation.turns.map((turn) => [turn.id, turn.text]));
  return conversation.questions
    .filter((question) => question.category !== 5)
    .map((question) => {
      const words = [...new Set(tokenize(question.text))];
      const evidence = new Set(question.evidence.flatMap((id) => tokenize(text.get(id) ?? '')));
      return words.length === 0 ? 0 : words.filter((word) => evidence.has(word)).length / words.length;
    });
});
const sharing = overlap.filter((share) => share > 0).length / overlap.length;
const meanShare = overlap.reduce((sum, share) => sum + share, 0) / overlap.length;

const best = (name: string) => interval(select(name, answerable), allAt(HEADLINE_CUT)).mean;
const order = [...retrievers].sort((a, b) => best(b.name) - best(a.name));
const namesWith = (wanted: string) =>
  others
    .filter((retriever) => verdict(againstBaseline(retriever.name, HEADLINE_CUT)) === wanted)
    .map((r) => r.name);
const list = (names: string[]) => (names.length === 0 ? 'none' : names.join('; '));
const cuts = (names: string[]) => (names.length === 0 ? 'no cut' : names.join(', '));
/** A size in percentage points, without a sign: for sentences that already say which way it goes. */
const size = (value: number) => (value * 100).toFixed(1);
const modelGap = againstBaseline('Sentence model', HEADLINE_CUT);
const fusion = 'BM25 + sentence model';
const fusionByCut = CUTS.map((k) => ({ k, verdict: verdict(againstBaseline(fusion, k)) }));
const cutsWhere = (wanted: string) =>
  fusionByCut.filter((entry) => entry.verdict === wanted).map((entry) => `k = ${entry.k}`);
const addedCuts = (wanted: string) =>
  CUTS.filter((k) => verdict(againstBaseline(ADDED, k)) === wanted).map((k) => `k = ${k}`);
/** A difference with what it amounts to, for a sentence. */
const described = (difference: Interval) =>
  `${signed(difference)}, ${{ better: 'established as better', worse: 'established as worse', no: 'not distinguishable' }[verdict(difference)]}`;
const recencyRows = select('Sentence model, with recency', answerable);
const recencyCost = pairedDifference(
  select('Sentence model', answerable).map(allAt(HEADLINE_CUT)),
  recencyRows.map(allAt(HEADLINE_CUT)),
  conversationsOf(recencyRows),
);

say(
  '## What this shows, and what it does not',
  [
    `- By "all in top ${HEADLINE_CUT}", the order is: ${order.map((retriever) => `${retriever.name} (${pct(best(retriever.name))})`).join(', ')}.`,
    `- **Against ${BASELINE} at top ${HEADLINE_CUT}:** established as better: ${list(namesWith('better'))}. Established as worse: ${list(namesWith('worse'))}. Not distinguishable from it on this data: ${list(namesWith('no'))}.`,
    `- **On these questions, plain word matching finds more than the sentence model the app uses**: ${size(-modelGap.mean)} percentage points more at top ${HEADLINE_CUT} (${size(-modelGap.high)} to ${size(-modelGap.low)}). The questions reuse the wording of the turn that answers them: ${pct(sharing)} of them share at least one word with it, after dropping stop words, and on average ${pct(meanShare)} of a question's words occur there. That is what word matching is good at. It is the opposite of the project's own calibration set, whose messages were written to share few words with the memory. Both are true, and together they say that recall should not rely on the model alone.`,
    `- **Whether adding the model to ${BASELINE} helps depends on how many turns are taken.** The fusion is established as worse at ${cuts(cutsWhere('worse'))}, not distinguishable at ${cuts(cutsWhere('no'))}, and established as better at ${cuts(cutsWhere('better'))}. At the top ${APP_CUT} that the app itself uses, it is ${verdict(againstBaseline(fusion, APP_CUT)) === 'no' ? `not distinguishable from ${BASELINE}` : `established as ${verdict(againstBaseline(fusion, APP_CUT))} than ${BASELINE}`}.`,
    `- **The recency term costs ${size(recencyCost.mean)} percentage points here (${size(recencyCost.low)} to ${size(recencyCost.high)}).** It is judged on a task it was not made for: in this dataset the answer is as likely to be in an old turn as in a recent one, while the app's formula assumes that recent things matter more. Whether that assumption holds for real use is not something this dataset can say, but the size of the cost is a reason to learn the weights rather than set them by hand.`,
    `- **Adding the two scores instead of fusing the two rankings** is, against ${BASELINE} on turns, established as better at ${cuts(addedCuts('better'))}, not distinguishable at ${cuts(addedCuts('no'))}, and established as worse at ${cuts(addedCuts('worse'))}. It needs no fitting. The learned ranker in \`research/ranker\` starts from this.`,
    `- **Searching the dataset's extracted statements instead of its turns:** at the top ${APP_CUT}, ${BASELINE} is ${described(againstTurns(BASELINE, APP_CUT))}, the sentence model ${described(againstTurns('Sentence model', APP_CUT))}, and the two scores added ${described(againstTurns(ADDED, APP_CUT))}. At most ${pct(extracted)} of the questions can be answered from statements at all, since not every answering turn was made into one.`,
    `- **Among the statements, the order of the two methods is the other way round.** Against ${BASELINE} at the top ${APP_CUT}, the sentence model is ${described(againstBaselineOnStatements(MODEL, APP_CUT))}, and the two scores added ${described(againstBaselineOnStatements(ADDED, APP_CUT))}.`,
    `- **Adding word matching to the sentence model, among the statements:** against the sentence model alone, the two scores added are ${described(againstModelOnStatements(ADDED, 1))} at the top 1, ${described(againstModelOnStatements(ADDED, APP_CUT))} at the top ${APP_CUT}, and ${described(againstModelOnStatements(ADDED, HEADLINE_CUT))} at the top ${HEADLINE_CUT}.`,
    "- The statements searched here are the dataset's, not the app's. How the app's own extracted memories compare, and how often a model would answer correctly from what was found, need a language model and are the next steps of this stage.",
  ].join('\n'),
);

const report = fileURLToPath(new URL('./RESULTS.md', import.meta.url));
await writeFile(report, `${lines.join('\n').trimEnd()}\n`);
execFileSync('pnpm', ['-w', 'exec', 'biome', 'format', '--write', report], { stdio: 'ignore' });
console.log(
  `wrote RESULTS.md: ${conversations.length} conversations, ${turns} turns, ${everyQuestion.length} questions`,
);
for (const retriever of retrievers) {
  console.log(`${retriever.name.padEnd(30)} all@${HEADLINE_CUT} ${pct(best(retriever.name))}`);
}
