/**
 * Writes, for every question of the benchmark and every turn of its conversation, the
 * scores each retrieval method gives that turn, and whether the turn holds the answer.
 * This is the training and evaluation data for the learned ranker in `research/`.
 *
 * The scores come from the same code and the same model as the benchmark, so a ranker
 * trained on this file is trained on what the app would compute. Run it with
 * `pnpm benchmark:features` after `pnpm fetch-model` and `pnpm fetch-benchmark-data`.
 *
 * Two files are written to `benchmark/data/features/` (not committed: they are derived from
 * the dataset): `locomo.f32`, one row of 32-bit floats per question and turn, and
 * `locomo.json`, which names the columns and says which rows belong to which question.
 */
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { cosine, HashingEmbedder, tokenize } from '@privatmemo/core';
import { loadLocalEncoder } from '../calibration/loadModel';
import { parseLocomo } from './locomo';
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

const rows: number[] = [];
const questions: {
  id: string;
  conversation: string;
  category: number;
  /** Index of the question's first row, and how many rows (turns) it has. */
  start: number;
  count: number;
}[] = [];
let rowCount = 0;

for (const conversation of conversations) {
  // A turn is searched with its speaker in front, as in the benchmark.
  const texts = conversation.turns.map((turn) => `${turn.speaker}: ${turn.text}`);
  const modelVectors = await encoder.embed(texts);
  const hashVectors = await hashing.embed(texts);
  const documents = texts.map((text) => tokenize(text));
  const newest = Math.max(...conversation.turns.map((turn) => turn.time ?? 0));
  const last = Math.max(1, conversation.turns.length - 1);

  for (const question of conversation.questions) {
    const [modelQuery = []] = await encoder.embed([question.text]);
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
        0.5 ** (ageDays / HALF_LIFE_DAYS),
        ageDays,
        index / last,
      );
      rowCount += 1;
    });
  }
}

const folder = new URL('./data/features/', import.meta.url);
await mkdir(folder, { recursive: true });
await writeFile(new URL('locomo.f32', folder), Buffer.from(Float32Array.from(rows).buffer));
await writeFile(
  new URL('locomo.json', folder),
  `${JSON.stringify({ dataset: 'locomo', revision: manifest.revision, columns: COLUMNS, rows: rowCount, questions })}\n`,
);
console.log(`wrote ${rowCount} rows of ${COLUMNS.length} columns for ${questions.length} questions`);
