import { test as base, expect, type Page } from '@playwright/test';

/**
 * Every test is watched for two things the app promises never to do: talk to another
 * origin, and break its own Content-Security-Policy. A test fails if either happens,
 * whatever else it was checking.
 */
export const test = base.extend<{ watched: undefined }>({
  watched: [
    async ({ page, baseURL }, use) => {
      const origin = new URL(baseURL ?? 'http://localhost').origin;
      const elsewhere: string[] = [];
      const errors: string[] = [];
      page.on('request', (request) => {
        const url = new URL(request.url());
        if (url.protocol !== 'data:' && url.protocol !== 'blob:' && url.origin !== origin) {
          elsewhere.push(request.url());
        }
      });
      page.on('pageerror', (error) => errors.push(error.message));
      page.on('console', (message) => {
        if (message.type() === 'error' && /content security policy/i.test(message.text())) {
          errors.push(message.text());
        }
      });

      await use(undefined);

      expect(elsewhere, 'requests to another origin').toEqual([]);
      expect(errors, 'page errors and Content-Security-Policy violations').toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };

/** Goes from the landing page into the chat, the way a new visitor does. */
export async function start(page: Page, name = 'Alex'): Promise<void> {
  await page.goto('/');
  await page.getByRole('button', { name: 'Start free' }).first().click();
  await page.getByLabel('First name').fill(name);
  await page.getByRole('button', { name: /^Start talking to/ }).click();
  await expect(page.getByLabel('Message')).toBeVisible();
}

/**
 * Sends the access form, the way a visitor does, and waits until the browser holds a pass. The
 * answers go to the test server's local database.
 */
export async function grabCredits(page: Page): Promise<void> {
  const form = page.getByRole('form', { name: 'Get replies from a real language model' });
  await form.getByLabel('Email').fill('visitor@example.org');
  await form.getByLabel('How did you hear about PrivatMemo?').fill('From the browser tests');
  await form.getByLabel('What would you like to test?').fill('Everything');
  await form.getByRole('button', { name: 'Grab your free credits' }).click();
  await expect(form).toBeHidden();
  // The confirmation takes the form's place, and the focus with it.
  const done = page
    .getByRole('status')
    .filter({ hasText: /Done: this browser has \d+ model messages a day/ });
  await expect(done).toBeFocused();
}

/** Sends a message and waits until its reply, with its record, is on the page. */
export async function send(page: Page, text: string): Promise<void> {
  const replies = page.locator('.bubble-meta');
  const before = await replies.count();
  await page.getByLabel('Message').fill(text);
  await page.getByRole('button', { name: 'Send', exact: true }).click();
  await expect(replies).toHaveCount(before + 1);
}

/** The guided tour opens after the first message. Tests that are not about it close it. */
export async function skipTour(page: Page): Promise<void> {
  const skip = page.getByRole('button', { name: 'Skip tour' });
  if (await skip.isVisible()) await skip.click();
}

export const inspector = (page: Page) => page.getByRole('complementary', { name: /Memory Inspector/ });

export const goTo = (page: Page, name: 'Chat' | 'Memory' | 'Usage' | 'How it works') =>
  page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name, exact: true }).click();

/**
 * What the browser has stored for each memory: its text, its state, and which embedder made its
 * vector. In the order they were made, since the database itself returns them by their random ids.
 */
export function storedMemories(
  page: Page,
): Promise<{ text: string; status: string; model: string | null }[]> {
  return page.evaluate(async () => {
    const db = await new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open('privatmemo');
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    type Stored = { text: string; status: string; createdAt: number; embedding?: { model: string } };
    const all = await new Promise<Stored[]>((resolve) => {
      const request = db.transaction('memories').objectStore('memories').getAll();
      request.onsuccess = () => resolve(request.result);
    });
    db.close();
    all.sort((a, b) => a.createdAt - b.createdAt);
    return all.map((memory) => ({
      text: memory.text,
      status: memory.status,
      model: memory.embedding?.model ?? null,
    }));
  });
}
