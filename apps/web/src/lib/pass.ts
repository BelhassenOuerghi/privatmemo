/**
 * The access pass this browser holds, if any: what the access form gives back, and what requests to the
 * server carry. It is kept in `localStorage`, apart from the memories and conversations, so it is not part
 * of a download of the memory, and every tab of the app sees the same one.
 */
export interface PassStore {
  get(): string | null;
  set(pass: string): void;
  clear(): void;
  /** Called after the pass changes, in this tab or in another one. */
  subscribe(listener: () => void): () => void;
}

export const PASS_KEY = 'privatmemo.pass';

/**
 * Changed by every deletion of the answers, in any tab. A form whose answer arrives after it changed
 * was overtaken by an erase or a deletion, and its pass is deleted instead of used.
 */
export const RESET_KEY = 'privatmemo.access-reset';

/**
 * Passes whose answers are still to be deleted on the server, because it could not be reached when the
 * visitor asked. They are never sent with a request to a model, only with the deletion, which is tried
 * again each time the app opens. Each is kept under a key of its own, so that two tabs adding and
 * removing passes never overwrite each other.
 */
export interface DeletionQueue {
  list(): string[];
  add(pass: string): void;
  remove(pass: string): void;
}

export const DELETING_PREFIX = 'privatmemo.delete.';

export function memoryDeletions(initial: readonly string[] = []): DeletionQueue {
  const passes = new Set(initial);
  return {
    list: () => [...passes],
    add: (pass) => void passes.add(pass),
    remove: (pass) => void passes.delete(pass),
  };
}

export function browserDeletions(storage: () => Storage = () => window.localStorage): DeletionQueue {
  let store: Storage;
  try {
    store = storage();
    store.getItem(DELETING_PREFIX);
  } catch {
    return memoryDeletions();
  }
  const fallback = memoryDeletions();
  return {
    list() {
      try {
        const passes: string[] = [];
        for (let index = 0; index < store.length; index++) {
          const key = store.key(index);
          if (key?.startsWith(DELETING_PREFIX)) passes.push(key.slice(DELETING_PREFIX.length));
        }
        return [...new Set([...passes, ...fallback.list()])];
      } catch {
        return fallback.list();
      }
    },
    add(pass) {
      try {
        store.setItem(`${DELETING_PREFIX}${pass}`, '1');
      } catch {
        fallback.add(pass);
      }
    },
    remove(pass) {
      fallback.remove(pass);
      try {
        store.removeItem(`${DELETING_PREFIX}${pass}`);
      } catch {
        // Not stored, so nothing to remove.
      }
    },
  };
}

/** A value kept in memory only. Used in tests, and when the browser refuses to store anything. */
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
 * A value kept under `key` in this browser's `localStorage`. It is read every time, so a change made by
 * another tab counts at once. If storage cannot be used at all (some browsers throw as soon as
 * `localStorage` is touched when site data is blocked), it lasts as long as the page.
 */
export function browserPass(
  key: string = PASS_KEY,
  storage: () => Storage = () => window.localStorage,
  target: EventTarget | undefined = typeof window === 'undefined' ? undefined : window,
): PassStore {
  let store: Storage;
  try {
    store = storage();
    store.getItem(key);
  } catch {
    return memoryPass();
  }
  const listeners = new Set<() => void>();
  const changed = () => {
    for (const listener of listeners) listener();
  };
  target?.addEventListener('storage', (event) => {
    const changedKey = (event as StorageEvent).key;
    if (changedKey === key || changedKey === null) changed();
  });
  // Only used when storing failed (a full or locked storage), so the value at least lasts the page.
  let unsaved: string | null = null;
  return {
    get: () => {
      try {
        return store.getItem(key) ?? unsaved;
      } catch {
        return unsaved;
      }
    },
    set(pass) {
      try {
        store.setItem(key, pass);
        unsaved = null;
      } catch {
        unsaved = pass;
      }
      changed();
    },
    clear() {
      unsaved = null;
      try {
        store.removeItem(key);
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
