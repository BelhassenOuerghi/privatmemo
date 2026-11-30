/**
 * Writes, for every question of the benchmark and every turn of its conversation, the
 * scores each retrieval method gives that turn, and whether the turn holds the answer.
 * This is the training and evaluation data for the learned ranker in `research/`.
 *
 * The scores come from the same code and the same model as the benchmark, so a ranker
 * trained on this file is trained on what the app would compute. Run it with
 * `pnpm benchmark:features` after `pnpm fetch-model` and `pnpm fetch-benchmark-data`.
 *
 * The benchmark presents a turn in two ways: with the name of its speaker in front, which is
 * what its results are reported for and which was chosen after its first results, and as bare
 * text. Both are exported, so that what is learned can be checked against that choice.
 *
 * For each presentation two files are written to `benchmark/data/features/` (not committed:
 * they are derived from the dataset): `locomo-<presentation>.f32`, one row of 32-bit floats
 * per question and turn, and `locomo-<presentation>.json`, which names the columns and says
 * which rows belong to which question.
 *
 * A third pair, `locomo-turns.f32` and `.json`, has one row per turn and no question: what a
 * classifier that decides whether a message is worth remembering needs. See `TURN_COLUMNS`.
 */
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { cosine, HashingEmbedder, salience, tokenize } from '@privatmemo/core';
import { loadLocalEncoder } from '../calibration/loadModel';
import { SENTENCE_MODEL } from '../src/embedding/model';
import { parseLocomo } from './locomo';
import { VARIANTS } from './presentation';
import { bm25Scores } from './retrievers';

/** The columns of the feature file, in order. */
export const COLUMNS = [
  /** 1 when the turn holds the answer to the question, else 0. */
  'label',
  /** Cosine similarity of question and turn with the sentence model. */
  'model',
  /** Cosine similarity with the hashing embedder. */
  'hashing',
  /** Okapi BM25 score of the turn for the question. */
  'bm25',
  /** The engine's recency term: 1 for the newest session, halving every 30 days before it. */
  'recency',
  /** How many days before the conversation's last session the turn was said. */
  'age_days',
  /** Where the turn is in the conversation: 0 for the first turn, 1 for the last. */
  'position',
] as const;

/**
 * The columns of the turn file, in order, before the two vectors of the turn's bare text:
 * the sentence model's, then the hashing embedder's.
 */
export const TURN_COLUMNS = [
  /** 1 when an observation of the dataset cites the turn, else 0. */
  'label',
  /** The app's hand-written salience score for the text, between 0 and 1. */
  'salience',
  /** 1 when that score passes the app's gate and the message would go to the extractor. */
  'gate',
  /** How many words the text has. */
  'words',
] as const;

const HALF_LIFE_DAYS = 30;
const DAY_MS = 86_400_000;

const manifest = JSON.parse(await readFile(new URL('./data.manifest.json', import.meta.url), 'utf8')) as {
  revision: string;
  files: { path: string }[];
};
const { conversations } = parseLocomo(
  JSON.parse(await readFile(new URL(`./data/locomo/${manifest.files[0]?.path}`, import.meta.url), 'utf8')),
);

const hashing = new HashingEmbedder();
const encoder = await loadLocalEncoder();

interface QuestionRows {
  id: string;
  conversation: string;
  category: number;
  /** Index of the question's first row, and how many rows (turns) it has. */
  start: number;
  count: number;
}

const folder = new URL('./data/features/', import.meta.url);
/** A question reads the same in every presentation, so its vector is computed once. */
const questionVectors = new Map<string, number[]>();
await mkdir(folder, { recursive: true });

for (const variant of VARIANTS) {
  const rows: number[] = [];
  const questions: QuestionRows[] = [];
  let rowCount = 0;
  // The turn file is about the bare text, as a message is when it is typed into the app.
  const turnRows: number[] = [];
  const turns: { id: string; conversation: string }[] = [];

  for (const conversation of conversations) {
    const texts = conversation.turns.map(variant.render);
    const modelVectors = await encoder.embed(texts);
    const hashVectors = await hashing.embed(texts);
    if (variant.key === 'text') {
      const observed = new Set(conversation.observed);
      conversation.turns.forEach((turn, index) => {
        const text = texts[index] ?? '';
        const scored = salience(text);
        turnRows.push(
          observed.has(turn.id) ? 1 : 0,
          scored.score,
          scored.worthRemembering ? 1 : 0,
          text.trim() === '' ? 0 : text.trim().split(/\s+/).length,
          ...(modelVectors[index] ?? []),
          ...(hashVectors[index] ?? []),
        );
        turns.push({ id: turn.id, conversation: conversation.id });
      });
    }
    const documents = texts.map((text) => tokenize(text));
    // As in the benchmark: the newest dated turn is "now", and a turn without a date has no recency.
    const times = conversation.turns.map((turn) => turn.time).filter((time): time is number => time !== null);
    const newest = times.length > 0 ? Math.max(...times) : 0;
    const last = Math.max(1, conversation.turns.length - 1);

    for (const question of conversation.questions) {
      const modelQuery = questionVectors.get(question.id) ?? (await encoder.embed([question.text]))[0] ?? [];
      questionVectors.set(question.id, modelQuery);
      const [hashQuery = []] = await hashing.embed([question.text]);
      const bm25 = bm25Scores(documents, tokenize(question.text));
      const evidence = new Set(question.evidence);
      questions.push({
        id: question.id,
        conversation: conversation.id,
        category: question.category,
        start: rowCount,
        count: conversation.turns.length,
      });
      conversation.turns.forEach((turn, index) => {
        const ageDays = turn.time === null ? 0 : (newest - turn.time) / DAY_MS;
        rows.push(
          evidence.has(turn.id) ? 1 : 0,
          cosine(modelQuery, modelVectors[index] ?? []),
          cosine(hashQuery, hashVectors[index] ?? []),
          bm25[index] ?? 0,
          turn.time === null ? 0 : 0.5 ** (ageDays / HALF_LIFE_DAYS),
          ageDays,
          index / last,
        );
        rowCount += 1;
      });
    }
  }

  await writeFile(new URL(`locomo-${variant.key}.f32`, folder), Buffer.from(Float32Array.from(rows).buffer));
  await writeFile(
    new URL(`locomo-${variant.key}.json`, folder),
    `${JSON.stringify({ dataset: 'locomo', revision: manifest.revision, presentation: variant.key, columns: COLUMNS, rows: rowCount, questions })}\n`,
  );
  console.log(
    `${variant.label}: wrote ${rowCount} rows of ${COLUMNS.length} columns for ${questions.length} questions`,
  );

  if (turns.length > 0) {
    const width = turnRows.length / turns.length;
    await writeFile(new URL('locomo-turns.f32', folder), Buffer.from(Float32Array.from(turnRows).buffer));
    await writeFile(
      new URL('locomo-turns.json', folder),
      `${JSON.stringify({
        dataset: 'locomo',
        revision: manifest.revision,
        presentation: variant.key,
        columns: TURN_COLUMNS,
        vectors: [
          { name: 'model', embedder: SENTENCE_MODEL.embedderId, dim: SENTENCE_MODEL.dim },
          { name: 'hashing', embedder: hashing.id, dim: hashing.dim },
        ],
        width,
        rows: turns.length,
        turns,
      })}\n`,
    );
    console.log(`Turns: wrote ${turns.length} rows of ${width} values`);
  }
}
