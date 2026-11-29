/** Messages between the page and the worker that runs the sentence model. */

export type WorkerRequest =
  /** Download, verify and start the model. `base` is the URL of the folder that holds its files. */
  { type: 'load'; base: string } | { type: 'embed'; id: number; texts: string[] };

export type WorkerResponse =
  | { type: 'ready' }
  /** The model could not be started. The page keeps using word matching. */
  | { type: 'failed'; reason: string }
  | { type: 'vectors'; id: number; vectors: number[][] }
  | { type: 'error'; id: number; reason: string };
