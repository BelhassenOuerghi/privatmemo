/**
 * Keeps several open tabs of the app from working against each other.
 *
 * Every tab has its own copy of the data in memory and writes to the same storage. Without
 * coordination a reply being written in one tab can put back what another tab has just
 * erased, because it finishes by saving the memories it started with.
 *
 * Two things prevent that. Changes to stored data run one at a time across all tabs, and
 * each starts from what storage holds at that moment. And a tab that has changed something
 * tells the others, which then read storage again.
 */
export interface Coordination {
  /** Runs `work` while no other tab is changing stored data. Waits for its turn if one is. */
  exclusive<T>(work: () => Promise<T>): Promise<T>;
  /** Tells the other tabs that stored data has changed. */
  announce(): void;
  /** Calls `listener` when another tab has changed stored data. Returns a function that stops it. */
  onChange(listener: () => void): () => void;
}

interface LockManagerLike {
  request<T>(name: string, callback: () => Promise<T>): Promise<T>;
}

/**
 * Coordination between tabs of one browser: the Web Locks API for taking turns, and a
 * BroadcastChannel for telling each other. A browser without one of them simply goes
 * without that part, which is how the app behaved before.
 */
export function browserCoordination(name = 'privatmemo'): Coordination {
  const locks = (globalThis.navigator as { locks?: LockManagerLike } | undefined)?.locks;
  const channel = typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel(name);
  return {
    exclusive: (work) => (locks ? locks.request(`${name}:data`, work) : work()),
    announce: () => channel?.postMessage('changed'),
    onChange(listener) {
      if (!channel) return () => {};
      const handler = () => listener();
      channel.addEventListener('message', handler);
      return () => channel.removeEventListener('message', handler);
    },
  };
}

/**
 * The same thing inside one process, for tests: every call to `tab()` is another tab of the
 * same browser. Like the real thing, a tab does not hear its own announcements.
 */
export function sharedCoordination(): { tab(): Coordination } {
  let queue: Promise<unknown> = Promise.resolve();
  const tabs = new Set<Set<() => void>>();
  return {
    tab() {
      const listeners = new Set<() => void>();
      tabs.add(listeners);
      return {
        exclusive(work) {
          const result = queue.then(work);
          queue = result.catch(() => undefined);
          return result;
        },
        announce() {
          for (const others of tabs) {
            if (others !== listeners) for (const listener of others) listener();
          }
        },
        onChange(listener) {
          listeners.add(listener);
          return () => {
            listeners.delete(listener);
          };
        },
      };
    },
  };
}
