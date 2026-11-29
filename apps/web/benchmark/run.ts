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
import { type Embedder, HashingEmbedder } from '@privatmemo/core';
import { loadLocalEncoder } from '../calibration/loadModel';
import { SENTENCE_MODEL } from '../src/embedding/model';
import {
  CATEGORIES,
  type Category,
  type Conversation,
  parseLocomo,
  type Question,
  type Turn,
} from './locomo';
import { clusterBootstrap, type Interval, outcomeAt, pairedDifference, reciprocalRank } from './metrics';
import { bm25, dense, engineScore, hybrid, type Retriever, recentWindow } from './retrievers';

const CUTS = [5, 10, 20] as const;
/** The cut the headline uses. The app itself puts at most four memories into a prompt. */
const HEADLINE_CUT = 10;
const SEEDS = [1, 2, 3, 4, 5];
const BASELINE = 'BM25';

/**
 * How a turn is presented to a retrieval method. The questions name a person ("When did
 * Caroline ...?"), while the turn that answers is in the first person and does not, so who
 * said a turn has to be part of what is searched. The bare text is run as well, to show how
 * much that matters for each method.
 */
const VARIANTS = [
  { key: 'speaker', label: 'With the speaker', render: (turn: Turn) => `${turn.speaker}: ${turn.text}` },
  { key: 'text', label: 'Text only', render: (turn: Turn) => turn.text },
] as const;
type Variant = (typeof VARIANTS)[number]['key'];
const MAIN: Variant = 'speaker';
const presented = (conversation: Conversation, render: (turn: Turn) => string): Conversation => ({
  ...conversation,
  turns: conversation.turns.map((turn) => ({ ...turn, text: render(turn) })),
});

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
    for (const k of [1, ...CUTS]) {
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

// ------------------------------------------------------------------------------------ report

const f3 = (value: number) => value.toFixed(3);
const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
const withInterval = (interval: Interval) =>
  `${pct(interval.mean)} (${pct(interval.low)} to ${pct(interval.high)})`;
const signed = (interval: Interval) => {
  const sign = (value: number) => `${value >= 0 ? '+' : ''}${(value * 100).toFixed(1)}`;
  return `${sign(interval.mean)} (${sign(interval.low)} to ${sign(interval.high)})`;
};
const table = (head: string[], rows: string[][]) =>
  [
    `| ${head.join(' | ')} |`,
    `| ${head.map(() => '---').join(' | ')} |`,
    ...rows.map((row) => `| ${row.join(' | ')} |`),
  ].join('\n');

const answerable = (scored: Scored) => scored.question.category !== 5;
const select = (name: string, keep: (scored: Scored) => boolean, variant: Variant = MAIN) =>
  (results.get(keyOf(variant, name)) ?? []).filter(keep);
const interval = (rows: readonly Scored[], value: (scored: Scored) => number, seed = 1) =>
  clusterBootstrap(
    rows.map(value),
    rows.map((scored) => scored.question.conversation),
    { seed },
  );
const allAt = (k: number) => (scored: Scored) => (scored.all[k] ? 1 : 0);
const anyAt = (k: number) => (scored: Scored) => (scored.any[k] ? 1 : 0);

const lines: string[] = [];
const say = (...blocks: string[]) => {
  for (const block of blocks) lines.push(block, '');
};

const everyQuestion = conversations.flatMap((conversation) => conversation.questions);
const turns = conversations.reduce((sum, conversation) => sum + conversation.turns.length, 0);
const answerableCount = everyQuestion.filter((question) => question.category !== 5).length;

say('# Retrieval benchmark: results', '<!-- Generated by `pnpm benchmark`. Edit run.ts, not this file. -->');
say(
  'How well do the retrieval methods available to the app find the turns of a long conversation that hold the answer to a question? This is measured on a public dataset, against the standard baseline, and reported whichever way it comes out.',
);
say(
  '## Read this first',
  [
    "- **This measures retrieval over raw conversation turns.** It does not measure the app's memory as a whole: the app stores short statements extracted from messages, not the messages themselves, and extraction needs a language model that this run does not use. It does not measure whether a model then answers correctly either. Both are later steps.",
    '- **The conversations are between two people**, not between a person and an assistant, so they are longer and more balanced than what the app sees.',
    `- **Ten conversations.** The ${answerableCount} questions are not independent: questions about one conversation tend to succeed or fail together. The intervals below are 95% bootstrap intervals that resample whole conversations, which is why they are wide. They are the honest ones.`,
    '- The methods are not tuned on this data. BM25 and the fusion use textbook settings; the sentence model and the hashing embedder are used exactly as the app uses them.',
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
        `${everyQuestion.length} used. Left out: ${excluded.noEvidence} that name no turn as evidence, ${excluded.unknownEvidence} that name a turn the conversation does not have.`,
      ],
      [
        'Unit of retrieval',
        'One turn, with the name of the speaker in front of it ("Caroline: I went to ..."). A picture shared in a turn is represented by its caption, as the dataset provides it.',
      ],
      [
        'Intervals',
        `95%, cluster bootstrap over conversations, 2000 resamples, seed 1. Repeated with seeds ${SEEDS.join(', ')} below.`,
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
  `## Results on the ${answerableCount} answerable questions`,
  `A question counts as answered at k when **all** the turns that hold its answer are among the top k. "Any" is the weaker reading: at least one of them is.`,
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
say(
  'At other cuts (all turns that hold the answer in the top k):',
  table(
    ['Method', 'k = 1', ...CUTS.map((k) => `k = ${k}`)],
    retrievers.map((retriever) => {
      const rows = select(retriever.name, answerable);
      return [retriever.name, ...[1, ...CUTS].map((k) => pct(interval(rows, allAt(k)).mean))];
    }),
  ),
);

const baseline = select(BASELINE, answerable);
say(
  `## Against ${BASELINE}`,
  `The difference to ${BASELINE} in percentage points, on the same questions, for "all in top ${HEADLINE_CUT}". The two methods are resampled together, so this interval is much narrower than the two above would suggest. A difference whose interval includes zero is not established by this data.`,
  table(
    ['Method', `Difference to ${BASELINE}`, 'Established?'],
    retrievers
      .filter((retriever) => retriever.name !== BASELINE)
      .map((retriever) => {
        const rows = select(retriever.name, answerable);
        const difference = pairedDifference(
          rows.map(allAt(HEADLINE_CUT)),
          baseline.map(allAt(HEADLINE_CUT)),
          rows.map((scored) => scored.question.conversation),
        );
        const verdict = difference.low > 0 ? 'better' : difference.high < 0 ? 'worse' : 'no';
        return [retriever.name, signed(difference), verdict];
      }),
  ),
);

say(
  '## Why the speaker is part of the turn',
  `The first run of this benchmark searched the bare text of each turn, and the sentence model did no better than word hashing. Looking at what it retrieved showed why: a question names a person ("When did Caroline go to the support group?"), the turn that answers it is in the first person and does not ("I went to a support group yesterday"), and the model was drawn to turns in which someone else addresses Caroline by name. Putting the speaker in front of each turn is the usual way to index a dialogue, and it is what the tables above use. Both are shown here, for "all in top ${HEADLINE_CUT}", so the size of the effect is on record. The choice was made after seeing results on this same data, which is one more reason to read the numbers as a comparison of methods and not as a score.`,
  table(
    ['Method', ...VARIANTS.map((variant) => variant.label), 'Difference'],
    retrievers.map((retriever) => {
      const [withSpeaker = [], textOnly = []] = VARIANTS.map((variant) =>
        select(retriever.name, answerable, variant.key),
      );
      const difference = pairedDifference(
        withSpeaker.map(allAt(HEADLINE_CUT)),
        textOnly.map(allAt(HEADLINE_CUT)),
        withSpeaker.map((scored) => scored.question.conversation),
      );
      return [
        retriever.name,
        pct(interval(withSpeaker, allAt(HEADLINE_CUT)).mean),
        pct(interval(textOnly, allAt(HEADLINE_CUT)).mean),
        signed(difference),
      ];
    }),
  ),
);

say(
  '## By kind of question',
  `All turns that hold the answer in the top ${HEADLINE_CUT}.`,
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
  `The ${everyQuestion.length - answerableCount} questions about something that did not happen. The dataset still names turns for them: the ones a careless reader would be misled by. Finding those turns is not success, and not finding them is not failure, so these numbers are given for completeness only.`,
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

const spread = retrievers.map((retriever) => {
  const rows = select(retriever.name, answerable);
  const bounds = SEEDS.map((seed) => interval(rows, allAt(HEADLINE_CUT), seed));
  const range = (pick: (bound: Interval) => number) =>
    Math.max(...bounds.map(pick)) - Math.min(...bounds.map(pick));
  return Math.max(
    range((bound) => bound.low),
    range((bound) => bound.high),
  );
});
say(
  '## How much the intervals depend on the random seed',
  `The bootstrap draws at random. Repeated with seeds ${SEEDS.join(', ')}, the ends of the intervals in the main table move by at most ${(Math.max(...spread) * 100).toFixed(1)} percentage points. The methods themselves involve no randomness: the same question always gets the same ranking.`,
);

const best = (name: string) => interval(select(name, answerable), allAt(HEADLINE_CUT)).mean;
const order = [...retrievers].sort((a, b) => best(b.name) - best(a.name));
const againstBaseline = (name: string) => {
  const rows = select(name, answerable);
  return pairedDifference(
    rows.map(allAt(HEADLINE_CUT)),
    baseline.map(allAt(HEADLINE_CUT)),
    rows.map((scored) => scored.question.conversation),
  );
};
const others = retrievers.filter((retriever) => retriever.name !== BASELINE);
const better = others.filter((retriever) => againstBaseline(retriever.name).low > 0).map((r) => r.name);
const worse = others.filter((retriever) => againstBaseline(retriever.name).high < 0).map((r) => r.name);
const undecided = others
  .filter((retriever) => !better.includes(retriever.name) && !worse.includes(retriever.name))
  .map((r) => r.name);
const list = (names: string[]) => (names.length === 0 ? 'none' : names.join('; '));
const modelGap = againstBaseline('Sentence model');
const recencyCost = pairedDifference(
  select('Sentence model, with recency', answerable).map(allAt(HEADLINE_CUT)),
  select('Sentence model', answerable).map(allAt(HEADLINE_CUT)),
  select('Sentence model', answerable).map((scored) => scored.question.conversation),
);

say(
  '## What this shows, and what it does not',
  [
    `- By "all in top ${HEADLINE_CUT}", the order is: ${order.map((retriever) => `${retriever.name} (${pct(best(retriever.name))})`).join(', ')}.`,
    `- **Against ${BASELINE}:** established as better: ${list(better)}. Established as worse: ${list(worse)}. Not distinguishable from it on this data: ${list(undecided)}.`,
    `- **On these questions, plain word matching beats the sentence model the app uses**, by ${signed(modelGap)} percentage points. The questions name people, places and things that appear in the answering turn word for word, which is what word matching is good at. This is the opposite of the project's own calibration set, whose messages were written to share no words with the memory. Both are true, and together they say that recall should not rely on the model alone.`,
    `- **The recency term costs ${signed({ mean: -recencyCost.mean, low: -recencyCost.high, high: -recencyCost.low })} percentage points here.** It is judged on a task it was not made for: in this dataset the answer is as likely to be in an old turn as in a recent one, while the app's formula assumes that recent things matter more. Whether that assumption holds for real use is not something this dataset can say, but the size of the cost is a reason to learn the weights rather than set them by hand.`,
    "- None of this says how the app's extracted memories compare with raw turns, or how often a model would answer correctly from what was retrieved. Those need a language model and are the next steps of this stage.",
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
