import type { RecallState } from './embedderSwitch';
import { SENTENCE_MODEL } from './model';

/** How an embedder found the memories for a reply, in words. The id is shown next to it. */
export function describeEmbedder(id: string): string {
  if (id === SENTENCE_MODEL.embedderId) return 'by meaning, with a sentence model that runs in this browser';
  if (id.startsWith('hash-')) return 'by matching words';
  return 'by an earlier method';
}

const WHY_NOT: Record<NonNullable<RecallState['reason']>, string> = {
  unsupported: 'This browser cannot run the sentence model.',
  'data-saver': 'The sentence model was not downloaded because this browser asks sites to save data.',
  'load-failed': 'The sentence model could not be loaded in this browser.',
  stopped: 'The sentence model stopped working, so the app went back to matching words.',
};

/** One or two sentences on how memories are being found right now. */
export function describeRecall(state: RecallState): string {
  if (state.mode === 'meaning') {
    return 'Memories are found by meaning. A small sentence model runs in this browser, so your text is not sent anywhere for this.';
  }
  if (state.mode === 'loading') {
    return 'The sentence model is loading. Until it is ready, memories are found by matching words.';
  }
  const why = state.reason ? ` ${WHY_NOT[state.reason]}` : '';
  return `Memories are found by matching words.${why}`;
}
