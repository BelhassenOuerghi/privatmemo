import { describe, expect, it } from 'vitest';
import { browserCoordination, sharedCoordination } from '../src/lib/coordination';

const tick = (ms = 0) => new Promise((resolve) => setTimeout(resolve, ms));

describe('sharedCoordination', () => {
  it('runs changes one at a time, across tabs, in the order they were asked for', async () => {
    const browser = sharedCoordination();
    const [first, second] = [browser.tab(), browser.tab()];
    const log: string[] = [];
    const slow = first.exclusive(async () => {
      log.push('first starts');
      await tick(10);
      log.push('first ends');
      return 1;
    });
    const quick = second.exclusive(async () => {
      log.push('second runs');
      return 2;
    });
    expect(await Promise.all([slow, quick])).toEqual([1, 2]);
    expect(log).toEqual(['first starts', 'first ends', 'second runs']);
  });

  it('lets the next change run after one that failed', async () => {
    const tab = sharedCoordination().tab();
    await expect(
      tab.exclusive(async () => {
        throw new Error('storage is full');
      }),
    ).rejects.toThrow('storage is full');
    expect(await tab.exclusive(async () => 'fine')).toBe('fine');
  });

  it('tells the other tabs about a change, and not the tab that made it', () => {
    const browser = sharedCoordination();
    const [first, second, third] = [browser.tab(), browser.tab(), browser.tab()];
    const heard: string[] = [];
    first.onChange(() => heard.push('first'));
    const stop = second.onChange(() => heard.push('second'));
    third.onChange(() => heard.push('third'));

    first.announce();
    expect(heard).toEqual(['second', 'third']);

    stop();
    first.announce();
    expect(heard).toEqual(['second', 'third', 'third']);
  });
});

describe('browserCoordination', () => {
  it('takes turns through the Web Locks API where the runtime has one, and runs directly where it does not', async () => {
    // Works either way; with locks, two changes on the same name never overlap.
    const first = browserCoordination('test-turns');
    const second = browserCoordination('test-turns');
    let running = 0;
    let overlapped = false;
    const work = async () => {
      running += 1;
      if (running > 1) overlapped = true;
      await tick(5);
      running -= 1;
    };
    await Promise.all([first.exclusive(work), second.exclusive(work), first.exclusive(work)]);
    const hasLocks = typeof (globalThis.navigator as { locks?: unknown } | undefined)?.locks === 'object';
    if (hasLocks) expect(overlapped).toBe(false);
    expect(running).toBe(0);
  });

  it('carries an announcement from one tab to another over a BroadcastChannel', async () => {
    const first = browserCoordination('test-announce');
    const second = browserCoordination('test-announce');
    let heardBySecond = 0;
    let heardByFirst = 0;
    const stopSecond = second.onChange(() => heardBySecond++);
    const stopFirst = first.onChange(() => heardByFirst++);
    first.announce();
    await tick(20);
    expect(heardBySecond).toBe(1);
    expect(heardByFirst).toBe(0);
    stopSecond();
    stopFirst();
  });
});
