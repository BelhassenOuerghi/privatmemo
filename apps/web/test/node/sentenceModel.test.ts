/**
 * Runs the real model: the same files and the same WebAssembly runtime as the browser.
 * The files are not in the repository. Locally these tests are skipped until
 * `pnpm fetch-model` has been run; in CI the model is fetched first, and a missing
 * model is a failure, so they can never be skipped there without anyone noticing.
 */
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { cosine, HashingEmbedder } from '@privatmemo/core';
import { beforeAll, describe, expect, it } from 'vitest';
import { chooseDuplicate, chooseMinRelevance, chooseRelated, quality } from '../../calibration/analysis';
import { loadDataset, loadLocalEncoder, modelIsPresent } from '../../calibration/loadModel';
import { duplicatePairs, labelled, type Measured, measure } from '../../calibration/measure';
import { fetchModelFiles } from '../../src/embedding/fetchModel';
import { PINNED_FILES, SENTENCE_CALIBRATION, SENTENCE_MODEL } from '../../src/embedding/model';
import type { SentenceEncoder } from '../../src/embedding/sentenceEncoder';

const present = await modelIsPresent();
const manifest = JSON.parse(
  await readFile(new URL('../../model.manifest.json', import.meta.url), 'utf8'),
) as {
  name: string;
  revision: string;
  files: { path: string; bytes: number; sha256: string }[];
};

describe('the model files', () => {
  it('are present whenever the tests run in CI', () => {
    if (process.env.CI) expect(present, 'run `pnpm fetch-model` before the tests').toBe(true);
  });

  it('names the files the app loads, each with a size and a checksum', async () => {
    expect(manifest.name).toBe(SENTENCE_MODEL.name);
    expect(manifest.revision).toMatch(/^[0-9a-f]{40}$/);
    expect(manifest.files.map((file) => file.path).sort()).toEqual(
      Object.values(SENTENCE_MODEL.files).sort(),
    );
    for (const file of manifest.files) {
      expect(file.bytes).toBeGreaterThan(0);
      expect(file.sha256).toMatch(/^[0-9a-f]{64}$/);
    }
  });

  it.skipIf(!present)('on disk are byte for byte the ones the manifest pins', async () => {
    for (const file of manifest.files) {
      const bytes = await readFile(
        new URL(`../../public/models/${manifest.name}/${file.path}`, import.meta.url),
      );
      expect(bytes.length, file.path).toBe(file.bytes);
      expect(createHash('sha256').update(bytes).digest('hex'), file.path).toBe(file.sha256);
    }
  });
});

describe.skipIf(!present)('the download the browser makes', () => {
  /** Serves the files from disk, the way the app's own origin does. */
  const fromDisk = async (url: string) => {
    const path = new URL(url).pathname.replace('/models/', '');
    return new Response(await readFile(new URL(`../../public/models/${path}`, import.meta.url)));
  };
  const base = `https://app.example/models/${SENTENCE_MODEL.name}/`;

  it('accepts the real files: they match the size and checksum the app pins', async () => {
    const files = await fetchModelFiles(fromDisk, base);
    expect(files.model.length).toBe(PINNED_FILES.find((file) => file.path.endsWith('.onnx'))?.bytes);
    expect(files.tokenizer).toHaveProperty('model');
    expect(files.tokenizerConfig).toHaveProperty('tokenizer_class');
  });

  it('refuses a model file that was cut short', async () => {
    const truncated = async (url: string) => {
      const response = await fromDisk(url);
      return url.endsWith('.onnx') ? new Response((await response.arrayBuffer()).slice(0, 1000)) : response;
    };
    await expect(fetchModelFiles(truncated, base)).rejects.toThrow('expected 22972370 bytes, received 1000');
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

  it('handles an empty text', async () => {
    const [empty = []] = await encoder.embed(['']);
    expect(empty).toHaveLength(SENTENCE_MODEL.dim);
    expect(empty.every(Number.isFinite)).toBe(true);
  });

  it('cuts a long text at exactly 256 tokens', async () => {
    // "word" is one token, and the opening and closing tokens take two places: 254 words fill the limit.
    const [long, atLimit, justUnder] = await encoder.embed([
      'word '.repeat(600),
      'word '.repeat(254),
      'word '.repeat(253),
    ]);
    expect(long).toEqual(atLimit);
    expect(long).not.toEqual(justUnder);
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
      minRelevance: chooseMinRelevance(labelled(measured.recall)),
      related: chooseRelated(labelled(measured.related)),
      duplicate: chooseDuplicate(duplicatePairs(measured.statements)),
    });
  });

  it('keeps the quality the report states at those cut-offs', () => {
    const recall = quality(labelled(measured.recall), SENTENCE_CALIBRATION.minRelevance);
    // One wrongly recalled memory among several hundred irrelevant pairs, as the report lists it.
    expect(recall.falsePositives).toBeLessThanOrEqual(1);
    expect(recall.precision).toBeGreaterThanOrEqual(0.95);
    expect(recall.recall).toBeGreaterThanOrEqual(0.75);

    const related = quality(labelled(measured.related), SENTENCE_CALIBRATION.related);
    expect(related.recall).toBeGreaterThanOrEqual(0.9);

    const duplicates = quality(duplicatePairs(measured.statements), SENTENCE_CALIBRATION.duplicate);
    expect(duplicates.falsePositives).toBe(0);
  });

  it('earns its place on messages that do not name the memory; on direct questions word matching does as well', async () => {
    const lexical = new HashingEmbedder();
    const byWords = await measure((texts) => lexical.embed(texts), await loadDataset());
    const found = (pairs: typeof measured.recall, cut: number, direct: boolean) =>
      labelled(pairs).filter((pair) => pair.positive && pair.direct === direct && pair.score >= cut).length;

    const model = SENTENCE_CALIBRATION.minRelevance;
    const words = lexical.calibration.minRelevance;
    // Indirect: "Any tips for my morning jog?" for "Goes running three times a week".
    expect(found(measured.recall, model, false)).toBeGreaterThanOrEqual(
      3 * found(byWords.recall, words, false),
    );
    // Direct: "What am I allergic to?" for "Is allergic to peanuts". The words are shared, so both find it.
    expect(
      Math.abs(found(measured.recall, model, true) - found(byWords.recall, words, true)),
    ).toBeLessThanOrEqual(2);
  });

  it('cannot be trusted to tell two statements apart that differ in a day, a time or a count', () => {
    // The reason the duplicate cut-off is at its strictest value.
    const close = measured.statements.filter((pair) => pair.kind === 'different' && pair.score >= 0.9);
    expect(close.map((pair) => pair.note)).toEqual(expect.arrayContaining(['a day', 'a time', 'a count']));
    expect(SENTENCE_CALIBRATION.duplicate).toBe(0.99);
  });

  it('only holds for English: unrelated text in a script it cannot read passes the recall gate', () => {
    const cut = SENTENCE_CALIBRATION.minRelevance;
    const passing = (language: string, pick: 'unrelated' | 'unrelatedToEnglish') =>
      measured.languages
        .find((result) => result.language === language)
        ?.[pick].filter((score) => score >= cut).length;
    expect(passing('English', 'unrelated')).toBe(0);
    for (const language of ['Russian', 'Arabic', 'Japanese']) expect(passing(language, 'unrelated')).toBe(24);
    // With the memories kept in English, as the app stores them, nothing unrelated gets through.
    for (const result of measured.languages) expect(passing(result.language, 'unrelatedToEnglish')).toBe(0);
  });

  it('cannot tell a statement from its denial, which is why polarity is checked separately', () => {
    for (const pair of measured.statements.filter((statement) => statement.kind === 'negation')) {
      expect(pair.score).toBeGreaterThan(0.75);
    }
  });
});
