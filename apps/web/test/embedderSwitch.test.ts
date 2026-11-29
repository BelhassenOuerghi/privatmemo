import { type Embedder, HashingEmbedder } from '@privatmemo/core';
import { describe, expect, it } from 'vitest';
import { describeEmbedder, describeRecall } from '../src/embedding/describe';
import { createEmbedderSwitch } from '../src/embedding/embedderSwitch';
import { SENTENCE_MODEL } from '../src/embedding/model';
import { readableByModel } from '../src/embedding/readable';

const lexical = new HashingEmbedder();

function fakeModel(): Embedder & { fail: boolean } {
  return {
    id: 'model-test',
    dim: 384,
    calibration: lexical.calibration,
    storesVectors: true,
    fail: false,
    async embed(texts) {
      if (this.fail) throw new Error('the sentence model stopped answering');
      return texts.map(() => [1]);
    },
  };
}

/** A load that the test settles by hand. */
function deferred() {
  let resolve: (embedder: Embedder) => void = () => {};
  let reject: (error: Error) => void = () => {};
  let calls = 0;
  const promise = new Promise<Embedder>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return {
    load: () => {
      calls += 1;
      return promise;
    },
    resolve,
    reject,
    calls: () => calls,
  };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 0));

describe('createEmbedderSwitch', () => {
  it('starts on word matching, loads when asked, and moves to the model once it is ready', async () => {
    const pending = deferred();
    const embedders = createEmbedderSwitch(lexical, pending.load);
    expect(embedders.state()).toEqual({ mode: 'word-matching' });
    expect(embedders.forMessage('hello')).toBe(lexical);
    expect(pending.calls()).toBe(0);

    embedders.start();
    expect(embedders.state()).toEqual({ mode: 'loading' });
    // Still usable while loading.
    expect(embedders.forMessage('hello')).toBe(lexical);

    pending.resolve(fakeModel());
    await settle();
    expect(embedders.state()).toEqual({ mode: 'meaning' });
    expect(embedders.forMessage('hello').id).toBe('model-test');
    expect(embedders.forMessage('hello').storesVectors).toBe(true);
    expect(embedders.fallback).toBe(lexical);
  });

  it('loads only once, however often it is started', () => {
    const pending = deferred();
    const embedders = createEmbedderSwitch(lexical, pending.load);
    embedders.start();
    embedders.start();
    expect(pending.calls()).toBe(1);
  });

  it('stays on word matching, and says why, when the model cannot be loaded', async () => {
    const pending = deferred();
    const embedders = createEmbedderSwitch(lexical, pending.load);
    embedders.start();
    pending.reject(new Error('tokenizer.json: the checksum does not match'));
    await settle();
    expect(embedders.state()).toEqual({ mode: 'word-matching', reason: 'load-failed' });
    expect(embedders.forMessage('hello')).toBe(lexical);
  });

  it('never loads when it was told not to, and keeps the reason', () => {
    const embedders = createEmbedderSwitch(lexical, null, { unavailable: 'data-saver' });
    embedders.start();
    expect(embedders.state()).toEqual({ mode: 'word-matching', reason: 'data-saver' });
  });

  it('goes back to word matching for good when the model fails while in use', async () => {
    const pending = deferred();
    const model = fakeModel();
    const embedders = createEmbedderSwitch(lexical, pending.load);
    embedders.start();
    pending.resolve(model);
    await settle();

    const inUse = embedders.forMessage('hello');
    expect(await inUse.embed(['a'])).toEqual([[1]]);
    model.fail = true;
    // The failing call still fails, so the turn that made it can fall back itself.
    await expect(inUse.embed(['a'])).rejects.toThrow('stopped answering');
    expect(embedders.state()).toEqual({ mode: 'word-matching', reason: 'stopped' });
    expect(embedders.forMessage('hello')).toBe(lexical);
  });

  it('uses the model only for a message the model can read', async () => {
    const pending = deferred();
    const embedders = createEmbedderSwitch(lexical, pending.load, { reads: readableByModel });
    embedders.start();
    pending.resolve(fakeModel());
    await settle();

    expect(embedders.forMessage('What should a doctor like me read?').id).toBe('model-test');
    // Another script reaches the model as unknown tokens, so these are matched by words.
    expect(embedders.forMessage('私はどの都市に住んでいますか？')).toBe(lexical);
    expect(embedders.forMessage('Где я живу?')).toBe(lexical);
    // The state does not change: the model is still what the app uses where it can.
    expect(embedders.state()).toEqual({ mode: 'meaning' });
  });

  it('tells subscribers about every change, until they unsubscribe', async () => {
    const pending = deferred();
    const embedders = createEmbedderSwitch(lexical, pending.load);
    const seen: string[] = [];
    const unsubscribe = embedders.subscribe(() => seen.push(embedders.state().mode));
    embedders.start();
    pending.resolve(fakeModel());
    await settle();
    expect(seen).toEqual(['loading', 'meaning']);

    unsubscribe();
    await embedders
      .forMessage('hello')
      .embed(['a'])
      .catch(() => {});
    expect(seen).toHaveLength(2);
  });

  it('returns the same state object until the state changes', () => {
    // React compares snapshots by identity; a new object every time would re-render forever.
    const embedders = createEmbedderSwitch(lexical, deferred().load);
    expect(embedders.state()).toBe(embedders.state());
  });
});

describe('describing recall in words', () => {
  it('names how the memories of a reply were found', () => {
    expect(describeEmbedder(SENTENCE_MODEL.embedderId)).toContain('by meaning');
    expect(describeEmbedder(lexical.id)).toBe('by matching words');
    expect(describeEmbedder('something-else')).toBe('by an earlier method');
  });

  it('explains each state, and gives the reason when the model is not in use', () => {
    expect(describeRecall({ mode: 'meaning' })).toContain('your text is not sent anywhere for this');
    expect(describeRecall({ mode: 'loading' })).toContain('is loading');
    expect(describeRecall({ mode: 'word-matching' })).toBe('Memories are found by matching words.');
    expect(describeRecall({ mode: 'word-matching', reason: 'data-saver' })).toContain('save data');
    expect(describeRecall({ mode: 'word-matching', reason: 'load-failed' })).toContain('could not be loaded');
    expect(describeRecall({ mode: 'word-matching', reason: 'stopped' })).toContain('stopped working');
    expect(describeRecall({ mode: 'word-matching', reason: 'unsupported' })).toContain('cannot run');
  });
});

describe('readableByModel', () => {
  it('accepts text in Latin letters, whatever the language', () => {
    expect(readableByModel('What should a doctor like me read about AI?')).toBe(true);
    expect(readableByModel('Wo wohne ich nochmal?')).toBe(true);
    expect(readableByModel('Em que cidade é que eu moro?')).toBe(true);
  });

  it('refuses text in another script', () => {
    for (const text of [
      '私はどの都市に住んでいますか？',
      'В каком городе я живу?',
      'في أي مدينة أعيش؟',
      '我住在哪个城市？',
    ]) {
      expect(readableByModel(text), text).toBe(false);
    }
  });

  it('tolerates a word in another script inside an English sentence', () => {
    expect(
      readableByModel('My favourite dish at the Japanese place near my office is called 鮨, I think.'),
    ).toBe(true);
    // Half and half is not something the model can read.
    expect(readableByModel('I live in 東京都渋谷区')).toBe(false);
  });

  it('refuses text with no letters at all', () => {
    expect(readableByModel('')).toBe(false);
    expect(readableByModel('12:30 👍 !!!')).toBe(false);
  });
});
