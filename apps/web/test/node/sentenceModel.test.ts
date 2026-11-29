/**
 * Runs the real model: the same files and the same WebAssembly runtime as the browser.
 * The files are not in the repository. Locally these tests are skipped until
 * `pnpm fetch-model` has been run; in CI the model is fetched first, and a missing
 * model is a failure, so they can never be skipped there without anyone noticing.
 */
import { readFile } from 'node:fs/promises';
import { cosine, HashingEmbedder } from '@privatmemo/core';
import { beforeAll, describe, expect, it } from 'vitest';
import { chooseDuplicate, chooseMinRelevance, chooseRelated, quality } from '../../calibration/analysis';
import { loadDataset, loadLocalEncoder, modelIsPresent } from '../../calibration/loadModel';
import { duplicatePairs, type Measured, measure } from '../../calibration/measure';
import { SENTENCE_CALIBRATION, SENTENCE_MODEL } from '../../src/embedding/model';
import type { SentenceEncoder } from '../../src/embedding/sentenceEncoder';

const present = await modelIsPresent();

describe('the model files', () => {
  it('are present whenever the tests run in CI', () => {
    if (process.env.CI) expect(present, 'run `pnpm fetch-model` before the tests').toBe(true);
  });

  it('are the ones the manifest pins', async () => {
    const manifest = JSON.parse(
      await readFile(new URL('../../model.manifest.json', import.meta.url), 'utf8'),
    ) as { name: string; revision: string; files: { path: string; bytes: number; sha256: string }[] };
    expect(manifest.name).toBe(SENTENCE_MODEL.name);
    expect(manifest.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(manifest.files.map((file) => file.path).sort()).toEqual(
      Object.values(SENTENCE_MODEL.files).sort(),
    );
    for (const file of manifest.files) expect(file.sha256).toMatch(/^[0-9a-f]{64}$/);
  });
});

describe.skipIf(!present)('the sentence model', () => {
  let encoder: SentenceEncoder;
  let measured: Measured;

  beforeAll(async () => {
    encoder = await loadLocalEncoder();
    measured = await measure((texts) => encoder.embed(texts), await loadDataset());
  }, 120_000);

  it('gives 384 numbers of length 1', async () => {
    const [vector = []] = await encoder.embed(['Lives in Lisbon']);
    expect(vector).toHaveLength(SENTENCE_MODEL.dim);
    expect(Math.hypot(...vector)).toBeCloseTo(1, 6);
  });

  it('matches the reference implementation', async () => {
    // First values of the same sentences from the standard feature-extraction pipeline
    // (mean pooling, normalised) of Transformers.js 4.3.2 on the same model file.
    const reference: Record<string, number[]> = {
      'Lives in Lisbon': [0.022459, 0.027217, 0.00414, 0.020803, -0.014782, 0.040469],
      "I can't sleep well lately.": [0.034812, -0.081327, 0.031325, 0.117207, 0.112986, 0.001088],
    };
    for (const [text, expected] of Object.entries(reference)) {
      const [vector = []] = await encoder.embed([text]);
      for (const [index, value] of expected.entries()) expect(vector[index]).toBeCloseTo(value, 4);
    }
  });

  it('gives the same vector every time, whatever it is sent with', async () => {
    const [alone] = await encoder.embed(['Is allergic to peanuts']);
    const [, together] = await encoder.embed([
      'Something else entirely, and longer.',
      'Is allergic to peanuts',
    ]);
    expect(together).toEqual(alone);
  });

  it('handles an empty text and a very long one', async () => {
    const [empty = [], long = []] = await encoder.embed(['', 'word '.repeat(2000)]);
    expect(empty).toHaveLength(SENTENCE_MODEL.dim);
    expect(long).toHaveLength(SENTENCE_MODEL.dim);
    expect(long.every(Number.isFinite)).toBe(true);
  });

  it('matches by meaning where word matching cannot', async () => {
    const texts = [
      'What does a doctor like me need to know about AI?',
      'Works as a physician',
      'Has two children',
    ];
    const [question = [], physician = [], children = []] = await encoder.embed(texts);
    expect(cosine(question, physician)).toBeGreaterThan(SENTENCE_CALIBRATION.minRelevance);
    expect(cosine(question, children)).toBeLessThan(SENTENCE_CALIBRATION.minRelevance);

    // The same question shares no word with the memory, so the lexical embedder sees nothing.
    const [lexicalQuestion = [], lexicalPhysician = []] = await new HashingEmbedder().embed(texts);
    expect(cosine(lexicalQuestion, lexicalPhysician)).toBeLessThan(0.05);
  });

  it('has the cut-offs in the code that the rules pick on the labelled sentences', () => {
    expect(SENTENCE_CALIBRATION).toEqual({
      minRelevance: chooseMinRelevance(measured.recall),
      related: chooseRelated(measured.related),
      duplicate: chooseDuplicate(duplicatePairs(measured.statements)),
    });
  });

  it('keeps the quality the report states at those cut-offs', () => {
    const recall = quality(measured.recall, SENTENCE_CALIBRATION.minRelevance);
    expect(recall.falsePositives).toBe(0);
    expect(recall.recall).toBeGreaterThanOrEqual(0.75);

    const related = quality(measured.related, SENTENCE_CALIBRATION.related);
    expect(related.recall).toBeGreaterThanOrEqual(0.9);

    const duplicates = quality(duplicatePairs(measured.statements), SENTENCE_CALIBRATION.duplicate);
    expect(duplicates.falsePositives).toBe(0);
  });

  it('cannot tell a statement from its denial, which is why polarity is checked separately', () => {
    for (const pair of measured.statements.filter((statement) => statement.kind === 'negation')) {
      expect(pair.score).toBeGreaterThan(0.75);
    }
  });
});
