/**
 * The access pass this browser holds, if any: what the access form gives back, and what model requests
 * carry. It is kept in `localStorage`, apart from the memories and conversations, so it is not part of a
 * download of the memory, and every tab of the app sees the same one.
 */
export interface PassStore {
  get(): string | null;
  set(pass: string): void;
  clear(): void;
  /** Called after the pass changes, in this tab or in another one. */
  subscribe(listener: () => void): () => void;
}

export const PASS_KEY = 'privatmemo.pass';

/** A pass kept in memory only. Used in tests, and when the browser refuses to store anything. */
export function memoryPass(initial: string | null = null): PassStore {
  let pass = initial;
  const listeners = new Set<() => void>();
  const changed = () => {
    for (const listener of listeners) listener();
  };
  return {
    get: () => pass,
    set(next) {
      pass = next;
      changed();
    },
    clear() {
      pass = null;
      changed();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

/**
 * The pass kept in this browser's `localStorage`. It is read every time, so a pass set or cleared by
 * another tab counts at once. If storage cannot be used at all, the pass lasts as long as the page.
 */
export function browserPass(storage: Storage = window.localStorage, target: EventTarget = window): PassStore {
  try {
    storage.getItem(PASS_KEY);
  } catch {
    return memoryPass();
  }
  const listeners = new Set<() => void>();
  const changed = () => {
    for (const listener of listeners) listener();
  };
  target.addEventListener('storage', (event) => {
    if ((event as StorageEvent).key === PASS_KEY || (event as StorageEvent).key === null) changed();
  });
  // Only used when storing failed (a full or locked storage), so the pass at least lasts the page.
  let unsaved: string | null = null;
  return {
    get: () => {
      try {
        return storage.getItem(PASS_KEY) ?? unsaved;
      } catch {
        return unsaved;
      }
    },
    set(pass) {
      try {
        storage.setItem(PASS_KEY, pass);
        unsaved = null;
      } catch {
        unsaved = pass;
      }
      changed();
    },
    clear() {
      unsaved = null;
      try {
        storage.removeItem(PASS_KEY);
      } catch {
        // Nothing was stored, so there is nothing to remove.
      }
      changed();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}
