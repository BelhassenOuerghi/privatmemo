import { afterEach, describe, expect, it, vi } from 'vitest';
import { browserActivity, CLAIM_TIMEOUT_MS, sharedActivity } from '../src/lib/activity';

/**
 * Waits until the tabs have the given statuses. Take-overs travel between tabs as events, and
 * how long that takes depends on what else the machine is doing, so the tests wait for the
 * outcome instead of for a fixed time.
 */
async function settled(tabs: { status(): string }[], expected: string[]) {
  const deadline = Date.now() + 2000;
  while (Date.now() < deadline && tabs.some((tab, index) => tab.status() !== expected[index])) {
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  expect(tabs.map((tab) => tab.status())).toEqual(expected);
}

describe('sharedActivity', () => {
  it('starts idle, and the tab that asks becomes the one in use', async () => {
    const browser = sharedActivity();
    const [first, second] = [browser.tab(), browser.tab()];
    expect([first.status(), second.status()]).toEqual(['idle', 'idle']);
    await first.claim();
    expect([first.status(), second.status()]).toEqual(['active', 'idle']);
  });

  it('pauses the tab that was in use when another one asks, and tells it', async () => {
    const browser = sharedActivity();
    const [first, second] = [browser.tab(), browser.tab()];
    const seen: string[] = [];
    first.subscribe(() => seen.push(first.status()));
    await first.claim();
    await second.claim();
    expect([first.status(), second.status()]).toEqual(['elsewhere', 'active']);
    expect(seen).toEqual(['active', 'elsewhere']);
  });

  it('gives it back to the tab that was paused when the other one is closed', async () => {
    const browser = sharedActivity();
    const [first, second] = [browser.tab(), browser.tab()];
    await first.claim();
    await second.claim();
    second.close();
    expect(first.status()).toBe('active');
  });

  it('lets a paused tab take over again', async () => {
    const browser = sharedActivity();
    const [first, second] = [browser.tab(), browser.tab()];
    await first.claim();
    await second.claim();
    await first.claim();
    expect([first.status(), second.status()]).toEqual(['active', 'elsewhere']);
    // The tab that is now paused is the one that carries on when this one closes.
    first.close();
    expect(second.status()).toBe('active');
  });

  it('stops telling a listener that has unsubscribed', async () => {
    const tab = sharedActivity().tab();
    let calls = 0;
    const stop = tab.subscribe(() => calls++);
    await tab.claim();
    stop();
    tab.close();
    expect(calls).toBe(1);
  });
});

describe('browserActivity', () => {
  const opened: { dispose(): void }[] = [];
  const open = (name: string) => {
    const tab = browserActivity(name);
    opened.push(tab);
    return tab;
  };
  afterEach(() => {
    for (const tab of opened.splice(0)) tab.dispose();
    vi.unstubAllGlobals();
  });

  const hasLocks = typeof (globalThis.navigator as { locks?: unknown } | undefined)?.locks === 'object';

  describe.skipIf(!hasLocks)('with the Web Locks API', () => {
    it('makes the tab that asks the one in use', async () => {
      const tab = open('activity-one');
      expect(tab.status()).toBe('idle');
      await tab.claim();
      expect(tab.status()).toBe('active');
      // Asking again changes nothing.
      await tab.claim();
      expect(tab.status()).toBe('active');
    });

    it('takes over from the tab in use at once, and that tab is told', async () => {
      const [first, second] = [open('activity-two'), open('activity-two')];
      await first.claim();
      await second.claim();
      await settled([first, second], ['elsewhere', 'active']);
    });

    it('lets the paused tab carry on by itself when the other one is closed', async () => {
      const [first, second] = [open('activity-three'), open('activity-three')];
      await first.claim();
      await second.claim();
      await settled([first, second], ['elsewhere', 'active']);
      second.dispose();
      await settled([first], ['active']);
    });

    it('lets the paused tab take over again when asked, and back, without getting stuck', async () => {
      const [first, second] = [open('activity-four'), open('activity-four')];
      await first.claim();
      await second.claim();
      await settled([first, second], ['elsewhere', 'active']);
      await first.claim();
      await settled([first, second], ['active', 'elsewhere']);
      await second.claim();
      await settled([first, second], ['elsewhere', 'active']);
    });

    it('keeps tabs of another name apart', async () => {
      const [mine, other] = [open('activity-five'), open('activity-six')];
      await mine.claim();
      await other.claim();
      await settled([mine, other], ['active', 'active']);
    });
  });

  /** A moment between two take-overs, as there always is when a person switches tabs. */
  const moment = () => new Promise((resolve) => setTimeout(resolve, 5));

  it('falls back to telling other tabs over a BroadcastChannel where there is no Web Locks API', async () => {
    vi.stubGlobal('navigator', {});
    const [first, second] = [open('activity-seven'), open('activity-seven')];
    await first.claim();
    expect(first.status()).toBe('active');
    await moment();
    await second.claim();
    await settled([first, second], ['elsewhere', 'active']);
    // And back: the message of the first take-over, long delivered, pauses nobody now.
    await moment();
    await first.claim();
    await settled([first, second], ['active', 'elsewhere']);
  });

  it('leaves exactly one tab in use when two take over at the same instant without Web Locks', async () => {
    // Without locks there is no telling which of two simultaneous take-overs was later. What
    // matters is that they do not both stay in use.
    vi.stubGlobal('navigator', {});
    const [first, second] = [open('activity-nine'), open('activity-nine')];
    await Promise.all([first.claim(), second.claim()]);
    await new Promise((resolve) => setTimeout(resolve, 50));
    expect([first.status(), second.status()].sort()).toEqual(['active', 'elsewhere']);
  });

  it('carries on without coordination when the lock manager never answers', async () => {
    vi.useFakeTimers();
    vi.stubGlobal('navigator', { locks: { request: () => new Promise(() => {}) } });
    const tab = open('activity-ten');
    let done = false;
    void tab.claim().then(() => {
      done = true;
    });
    expect(tab.status()).toBe('claiming');
    await vi.advanceTimersByTimeAsync(CLAIM_TIMEOUT_MS + 1);
    expect(tab.status()).toBe('active');
    expect(done).toBe(true);
    vi.useRealTimers();
  });

  it('counts every tab as in use where the browser has neither', async () => {
    vi.stubGlobal('navigator', {});
    vi.stubGlobal('BroadcastChannel', undefined);
    const [first, second] = [open('activity-eight'), open('activity-eight')];
    await first.claim();
    await second.claim();
    expect([first.status(), second.status()]).toEqual(['active', 'active']);
  });
});
