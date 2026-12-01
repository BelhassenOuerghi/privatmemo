import { describe, expect, it, vi } from 'vitest';
import {
  browserDeletions,
  browserPass,
  DELETING_PREFIX,
  memoryDeletions,
  memoryPass,
  PASS_KEY,
} from '../src/lib/pass';

/** The part of `localStorage` the pass uses, backed by a Map, with a switch to make it fail. */
function fakeStorage() {
  const map = new Map<string, string>();
  const failing = { get: false, set: false };
  const storage = {
    getItem: (key: string) => {
      if (failing.get) throw new Error('blocked');
      return map.get(key) ?? null;
    },
    setItem: (key: string, value: string) => {
      if (failing.set) throw new Error('full');
      map.set(key, value);
    },
    removeItem: (key: string) => map.delete(key),
  } as unknown as Storage;
  return { map, failing, storage };
}

describe('browserPass', () => {
  it('keeps the pass under its own key, and reads it again every time', () => {
    const { map, storage } = fakeStorage();
    const pass = browserPass(PASS_KEY, () => storage, new EventTarget());
    expect(pass.get()).toBeNull();
    pass.set('abc');
    expect(map.get(PASS_KEY)).toBe('abc');
    // Another tab replaces it: the next read sees that.
    map.set(PASS_KEY, 'def');
    expect(pass.get()).toBe('def');
    pass.clear();
    expect(map.has(PASS_KEY)).toBe(false);
  });

  it('tells its listeners about changes here and in other tabs, and stops when asked', () => {
    const target = new EventTarget();
    const pass = browserPass(PASS_KEY, () => fakeStorage().storage, target);
    const listener = vi.fn();
    const stop = pass.subscribe(listener);
    pass.set('abc');
    pass.clear();
    target.dispatchEvent(Object.assign(new Event('storage'), { key: PASS_KEY }));
    target.dispatchEvent(Object.assign(new Event('storage'), { key: 'something-else' }));
    target.dispatchEvent(Object.assign(new Event('storage'), { key: null }));
    expect(listener).toHaveBeenCalledTimes(4);
    stop();
    pass.set('def');
    expect(listener).toHaveBeenCalledTimes(4);
  });

  it('keeps the pass for the page when it cannot be stored, and works without storage at all', () => {
    const { failing, storage } = fakeStorage();
    const pass = browserPass(PASS_KEY, () => storage, new EventTarget());
    failing.set = true;
    pass.set('abc');
    expect(pass.get()).toBe('abc');
    failing.get = true;
    expect(pass.get()).toBe('abc');
    pass.clear();
    expect(pass.get()).toBeNull();

    const blocked = fakeStorage();
    blocked.failing.get = true;
    const fallback = browserPass(PASS_KEY, () => blocked.storage, new EventTarget());
    fallback.set('xyz');
    expect(fallback.get()).toBe('xyz');
  });
});

describe('browserPass when the browser blocks storage', () => {
  it('falls back to memory when merely reaching localStorage throws, instead of failing the page', () => {
    const pass = browserPass(PASS_KEY, () => {
      throw new DOMException('Access is denied for this document.', 'SecurityError');
    });
    expect(pass.get()).toBeNull();
    pass.set('abc');
    expect(pass.get()).toBe('abc');
  });

  it('falls back to memory for the passes to delete, too', () => {
    const queue = browserDeletions(() => {
      throw new DOMException('Access is denied for this document.', 'SecurityError');
    });
    queue.add('abc');
    expect(queue.list()).toEqual(['abc']);
  });
});

describe('browserDeletions', () => {
  /** A Storage with the key() and length that listing needs, backed by a Map. */
  function listable(map = new Map<string, string>()) {
    return {
      map,
      storage: {
        get length() {
          return map.size;
        },
        key: (index: number) => [...map.keys()][index] ?? null,
        getItem: (key: string) => map.get(key) ?? null,
        setItem: (key: string, value: string) => void map.set(key, value),
        removeItem: (key: string) => void map.delete(key),
      } as unknown as Storage,
    };
  }

  it('keeps each pass under a key of its own, so tabs adding and removing never overwrite each other', () => {
    const { map, storage } = listable(new Map([['privatmemo.pass', 'kept']]));
    const tabA = browserDeletions(() => storage);
    const tabB = browserDeletions(() => storage);
    tabA.add('p1');
    tabB.add('p2');
    tabA.remove('p1');
    expect(tabB.list()).toEqual(['p2']);
    expect([...map.keys()].sort()).toEqual([`${DELETING_PREFIX}p2`, 'privatmemo.pass']);
  });

  it('keeps a pass in memory when storing it fails', () => {
    const { storage } = listable();
    (storage as { setItem: unknown }).setItem = () => {
      throw new Error('full');
    };
    const queue = browserDeletions(() => storage);
    queue.add('p1');
    expect(queue.list()).toEqual(['p1']);
    queue.remove('p1');
    expect(queue.list()).toEqual([]);
  });

  it('has a memory version for tests', () => {
    const queue = memoryDeletions(['a']);
    queue.add('b');
    queue.remove('a');
    expect(queue.list()).toEqual(['b']);
  });
});

describe('memoryPass', () => {
  it('starts with what it is given and notifies on change', () => {
    const pass = memoryPass('abc');
    const listener = vi.fn();
    pass.subscribe(listener);
    expect(pass.get()).toBe('abc');
    pass.clear();
    expect(pass.get()).toBeNull();
    expect(listener).toHaveBeenCalledOnce();
  });
});
