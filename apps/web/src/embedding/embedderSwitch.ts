import type { Embedder } from '@privatmemo/core';

/** How memories are being found right now, for the interface to explain. */
export interface RecallState {
  mode: 'word-matching' | 'loading' | 'meaning';
  /** Why the sentence model is not in use, when it is not and was meant to be. */
  reason?: 'unsupported' | 'data-saver' | 'load-failed' | 'stopped';
}

/** The sentence model once it is running. */
export interface LoadedModel extends Embedder {
  /** Shuts the model down and frees what it holds. */
  dispose?(): void;
  /** Settles if the model stops by itself, for example because its worker crashed. */
  stopped?: Promise<unknown>;
}

/**
 * Chooses the embedder for each turn. The app starts with word matching, which needs nothing
 * downloaded, and moves to the sentence model once it has loaded. If the model cannot load,
 * or stops working later, the app stays on (or returns to) word matching.
 */
export interface EmbedderSwitch {
  /**
   * The embedder for a turn that starts with this message. Take it once per turn: it can change
   * between turns. It is the sentence model only when the model is running and can read the message.
   */
  forMessage(text: string): Embedder;
  /** Always available. A turn falls back to it if the current embedder fails part-way. */
  readonly fallback: Embedder;
  state(): RecallState;
  subscribe(listener: () => void): () => void;
  /** Begins loading the sentence model. Safe to call more than once. */
  start(): void;
}

export function createEmbedderSwitch(
  fallback: Embedder,
  /** Loads the sentence model. Null when it should not be loaded at all, with the reason in `unavailable`. */
  load: (() => Promise<LoadedModel>) | null,
  options: {
    unavailable?: RecallState['reason'];
    /** Whether the sentence model can read a text. A message it cannot read is matched by words. */
    reads?: (text: string) => boolean;
  } = {},
): EmbedderSwitch {
  const { unavailable = 'unsupported', reads = () => true } = options;
  let active: Embedder = fallback;
  let state: RecallState = load ? { mode: 'word-matching' } : { mode: 'word-matching', reason: unavailable };
  let started = false;
  const listeners = new Set<() => void>();

  const set = (next: RecallState, embedder: Embedder) => {
    state = next;
    active = embedder;
    for (const listener of listeners) listener();
  };

  /**
   * Puts a loaded model to use and watches it. The first sign of trouble, a failed request or
   * the model stopping by itself, sends the app back to word matching for good and shuts the
   * model down, so nothing is left running that is no longer used.
   */
  const use = (model: LoadedModel) => {
    const giveUp = () => {
      if (active !== watched) return;
      set({ mode: 'word-matching', reason: 'stopped' }, fallback);
      model.dispose?.();
    };
    const watched: Embedder = {
      id: model.id,
      dim: model.dim,
      calibration: model.calibration,
      storesVectors: model.storesVectors,
      async embed(texts) {
        try {
          return await model.embed(texts);
        } catch (error) {
          giveUp();
          throw error;
        }
      },
    };
    set({ mode: 'meaning' }, watched);
    void model.stopped?.then(giveUp, giveUp);
  };

  return {
    fallback,
    forMessage: (text) => (active === fallback || reads(text) ? active : fallback),
    state: () => state,
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    start() {
      if (started || !load) return;
      started = true;
      set({ mode: 'loading' }, fallback);
      // `load` is called inside the chain, so a loader that throws (a browser can refuse to create
      // a worker) ends the same way as one that rejects, and never reaches the caller.
      Promise.resolve()
        .then(load)
        .then(use, () => set({ mode: 'word-matching', reason: 'load-failed' }, fallback));
    },
  };
}
