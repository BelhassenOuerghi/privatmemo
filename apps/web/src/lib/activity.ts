/**
 * Only one tab of the app is in use at a time.
 *
 * Every tab keeps its own copy of the data in memory and writes to the same storage. Two
 * tabs that both write will sooner or later undo each other's work: a reply being written
 * in one puts back what the other has just erased. Making concurrent writers agree turned
 * out to be far more intricate than it is worth here, so there are none: the tab that was
 * opened or used last is the active one, and any other tab pauses until it is asked to take
 * over again.
 */
export type TabStatus =
  /** Has not asked to be the active tab. A tab that only shows the landing page stays here. */
  | 'idle'
  /** Has asked, and is about to be. */
  | 'claiming'
  | 'active'
  /** Another tab took over. This one is paused and changes nothing. */
  | 'elsewhere';

export interface TabActivity {
  status(): TabStatus;
  /** Makes this the active tab, taking over from whichever tab was. Resolves once it is. */
  claim(): Promise<void>;
  subscribe(listener: () => void): () => void;
}

/** How long a tab waits to be given the lock before it carries on without it. */
export const CLAIM_TIMEOUT_MS = 2000;

interface LockManagerLike {
  request(
    name: string,
    options: { steal?: boolean; signal?: AbortSignal },
    callback: () => unknown,
  ): Promise<unknown>;
}

/** The part every implementation shares: a status and the listeners told when it changes. */
function statusHolder() {
  let status: TabStatus = 'idle';
  const listeners = new Set<() => void>();
  return {
    get: () => status,
    set(next: TabStatus) {
      if (next === status) return;
      status = next;
      for (const listener of listeners) listener();
    },
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    /** Resolves when the status is `active`. */
    whenActive(): Promise<void> {
      if (status === 'active') return Promise.resolve();
      return new Promise((resolve) => {
        const stop = this.subscribe(() => {
          if (status !== 'active') return;
          stop();
          resolve();
        });
      });
    },
  };
}

/**
 * Activity across the tabs of one browser.
 *
 * With the Web Locks API, being active is holding a lock. Asking for it with `steal` takes
 * it from the tab that has it, which is told at once. A tab that lost it queues for it
 * again, so it becomes active by itself when the other tab is closed.
 *
 * Without Web Locks, tabs tell each other over a BroadcastChannel who has taken over. A
 * paused tab then does not carry on by itself when the other is closed; it has to be asked.
 * Without that either, every tab simply counts as active, as before this existed.
 */
export function browserActivity(name = 'privatmemo'): TabActivity & { dispose(): void } {
  const holder = statusHolder();
  const locks = (globalThis.navigator as { locks?: LockManagerLike } | undefined)?.locks;
  const channel = typeof BroadcastChannel === 'undefined' ? null : new BroadcastChannel(`${name}:active-tab`);
  const lockName = `${name}:active-tab`;

  // Each request for the lock gets a number. Only the latest one counts: an earlier request
  // that is granted late gives the lock straight back.
  let latest = 0;
  let queued: AbortController | null = null;
  let release: (() => void) | null = null;

  const request = (options: { steal?: boolean; signal?: AbortSignal }) => {
    if (!locks) return;
    const mine = ++latest;
    locks
      .request(lockName, options, () => {
        if (mine !== latest) return undefined;
        holder.set('active');
        // Held until another tab steals it or this tab is closed.
        return new Promise<void>((resolve) => {
          release = resolve;
        });
      })
      .then(
        () => undefined,
        () => {
          if (mine !== latest) return;
          if (holder.get() === 'active') {
            // Another tab took over. Wait in line, to carry on when that tab is closed.
            holder.set('elsewhere');
            queued = new AbortController();
            request({ signal: queued.signal });
          } else {
            // The browser would not give out a lock at all: carry on without coordination.
            holder.set('active');
          }
        },
      );
  };

  // Without locks: a tab says when it took over, and a tab that hears of a later take-over
  // than its own pauses. Messages can arrive late, so an earlier one must not pause anybody.
  let claimedAt = 0;
  if (!locks && channel) {
    channel.addEventListener('message', (event: MessageEvent<{ claimedAt?: number }>) => {
      const other = event.data?.claimedAt ?? 0;
      if (holder.get() === 'active' && other > claimedAt) holder.set('elsewhere');
    });
  }

  return {
    status: holder.get,
    subscribe: holder.subscribe,
    claim() {
      if (holder.get() === 'active') return Promise.resolve();
      if (!locks) {
        // The time of the take-over, with a random fraction so that two tabs taking over in the same
        // millisecond still differ: one of them pauses, never both and never neither.
        claimedAt = Math.max(Date.now(), claimedAt + 1) + Math.random();
        channel?.postMessage({ claimedAt });
        holder.set('active');
        return Promise.resolve();
      }
      queued?.abort();
      queued = null;
      holder.set('claiming');
      request({ steal: true });
      // A lock manager that never answers must not leave the app waiting: after a moment the tab
      // carries on without coordination, as it would in a browser that has none.
      setTimeout(() => {
        if (holder.get() === 'claiming') holder.set('active');
      }, CLAIM_TIMEOUT_MS);
      return holder.whenActive();
    },
    /** Gives the lock back. A closed tab does this by being closed; tests call it. */
    dispose() {
      latest += 1;
      queued?.abort();
      release?.();
      channel?.close();
      holder.set('idle');
    },
  };
}

/**
 * The same thing inside one process, for tests: every call to `tab()` is another tab of the
 * same browser. `close()` is what closing that tab does.
 */
export function sharedActivity(): { tab(): TabActivity & { close(): void } } {
  const tabs: ReturnType<typeof statusHolder>[] = [];
  /** Tabs that lost the lock and are waiting in line for it, oldest first. */
  const waiting: ReturnType<typeof statusHolder>[] = [];
  return {
    tab() {
      const holder = statusHolder();
      tabs.push(holder);
      return {
        status: holder.get,
        subscribe: holder.subscribe,
        async claim() {
          if (holder.get() === 'active') return;
          for (const other of tabs) {
            if (other !== holder && other.get() === 'active') {
              other.set('elsewhere');
              waiting.push(other);
            }
          }
          const index = waiting.indexOf(holder);
          if (index !== -1) waiting.splice(index, 1);
          holder.set('active');
        },
        close() {
          const wasActive = holder.get() === 'active';
          holder.set('idle');
          tabs.splice(tabs.indexOf(holder), 1);
          const index = waiting.indexOf(holder);
          if (index !== -1) waiting.splice(index, 1);
          if (wasActive) waiting.shift()?.set('active');
        },
      };
    },
  };
}
