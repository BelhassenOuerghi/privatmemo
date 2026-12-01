import type { Page } from '@playwright/test';
import { expect, grabCredits, inspector, send, skipTour, start, storedMemories, test } from './app';

const PAUSED = 'PrivatMemo is open in another tab.';
const paused = (page: Page) => page.getByRole('heading', { name: PAUSED });

/** How many messages the browser has stored. */
const storedMessages = (page: Page) =>
  page.evaluate(
    () =>
      new Promise<number>((resolve, reject) => {
        const opening = indexedDB.open('privatmemo');
        opening.onerror = () => reject(opening.error);
        opening.onsuccess = () => {
          const counting = opening.result.transaction('messages').objectStore('messages').count();
          counting.onsuccess = () => {
            opening.result.close();
            resolve(counting.result);
          };
        };
      }),
  );

/** What the server sends when a model answers: who is answering, the text, and the end. */
const MODEL_ANSWER = [
  { type: 'meta', provider: 'groq', providerLabel: 'Groq', model: 'test-model' },
  { type: 'delta', text: 'Noted.' },
  { type: 'done' },
]
  .map((event) => `data: ${JSON.stringify(event)}\n\n`)
  .join('');

/**
 * Stands in for a model on one page: chat requests are answered with `MODEL_ANSWER` once
 * `release` is called, and memory-extraction requests are recorded and answered with nothing.
 * The page first gets free credits from the real access form, since without them nothing is sent.
 */
async function stubModel(page: Page) {
  await grabCredits(page);
  let release: () => void = () => {};
  const held = new Promise<void>((resolve) => {
    release = resolve;
  });
  const extractions: string[] = [];
  await page.route('**/api/chat', async (route) => {
    await held;
    // The page may have given the request up in the meantime.
    await route
      .fulfill({ status: 200, contentType: 'text/event-stream', body: MODEL_ANSWER })
      .catch(() => {});
  });
  await page.route('**/api/extract', async (route) => {
    extractions.push(route.request().postData() ?? '');
    await route.fulfill({ json: { memories: [] } });
  });
  return { release: () => release(), extractions };
}

test.describe('one tab in use at a time', () => {
  test('a second tab takes over and the first pauses; closing the second lets the first carry on', async ({
    page,
    context,
  }) => {
    await start(page);
    await send(page, 'I live in Lisbon.');
    await skipTour(page);

    // A second tab of the same browser: its own page, the same storage.
    const other = await context.newPage();
    await other.goto('/app');
    await expect(other.getByText('I live in Lisbon.')).toBeVisible();
    await expect(paused(page)).toBeVisible();

    // What is done in the tab in use is saved, and the paused tab shows it once it carries on.
    await send(other, 'I am vegetarian.');
    await other.close();
    await expect(paused(page)).toHaveCount(0);
    await expect(page.getByText('I am vegetarian.')).toBeVisible();
  });

  test('the paused tab takes over again when asked, and shows what was done meanwhile', async ({
    page,
    context,
  }) => {
    await start(page);
    const other = await context.newPage();
    await other.goto('/app');
    await expect(paused(page)).toBeVisible();
    await send(other, 'I live in Lisbon.');

    await page.getByRole('button', { name: 'Use it here' }).click();
    await expect(page.getByText('I live in Lisbon.')).toBeVisible();
    await expect(paused(other)).toBeVisible();
    await other.close();
  });

  test('what was being typed is still there when the paused tab is used again', async ({ page, context }) => {
    await start(page);
    await page.getByLabel('Message').fill('I was in the middle of writing this');
    const other = await context.newPage();
    await other.goto('/app');
    await expect(paused(page)).toBeVisible();

    await page.getByRole('button', { name: 'Use it here' }).click();
    await expect(page.getByLabel('Message')).toHaveValue('I was in the middle of writing this');
    await other.close();
  });

  test('a paused tab says so on the sign-up form too, instead of a form that does nothing', async ({
    page,
    context,
  }) => {
    // The first tab was in use, erased everything, and is left on the start page.
    await start(page);
    page.on('dialog', (dialog) => void dialog.accept());
    await page.getByRole('button', { name: 'Erase everything on this device' }).click();
    await expect(page).toHaveURL(/\/$/);

    // Someone signs up in a second tab, which takes over.
    const other = await context.newPage();
    await start(other, 'Sam');

    await page.getByRole('button', { name: 'Start free' }).first().click();
    await expect(paused(page)).toBeVisible();
    await page.getByRole('button', { name: 'Use it here' }).click();
    await expect(page.getByLabel('Message')).toBeVisible();
    await expect(paused(other)).toBeVisible();
    await other.close();
  });

  test('a tab that only shows the start page does not take over', async ({ page, context }) => {
    await start(page);
    const other = await context.newPage();
    await other.goto('/');
    await expect(
      other.getByRole('heading', { name: 'A companion that actually remembers you.' }),
    ).toBeVisible();
    await other.waitForLoadState('networkidle');

    await expect(paused(page)).toHaveCount(0);
    await send(page, 'I live in Lisbon.');
    await other.close();
  });

  test('a reply from a model is followed by a request to extract memories from the message', async ({
    page,
  }) => {
    // Not about tabs: it shows that the stand-in model below works, so that the next test's
    // "no such request was made" means something.
    await start(page);
    const model = await stubModel(page);
    model.release();
    await send(page, 'I moved from Lisbon to Berlin last month.');
    expect(model.extractions).toHaveLength(1);
    expect(model.extractions[0]).toContain('I moved from Lisbon to Berlin last month.');
    await expect(inspector(page)).toContainText('test-model');
  });

  test('erasing in the tab in use is final: a reply being written in the other tab is dropped, and that tab sends nothing more', async ({
    page,
    context,
  }) => {
    await start(page);
    await send(page, 'I live in Lisbon.');
    await skipTour(page);

    // The first tab asks a model, which takes its time.
    const model = await stubModel(page);
    await page.getByLabel('Message').fill('I moved from Lisbon to Berlin last month.');
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    await expect(page.getByText('I moved from Lisbon to Berlin last month.')).toBeVisible();

    // The app is opened in a second tab. The first pauses at once, in the middle of its reply.
    const other = await context.newPage();
    await other.goto('/app');
    await expect(paused(page)).toBeVisible();

    other.on('dialog', (dialog) => void dialog.accept());
    await other.getByRole('button', { name: 'Erase everything on this device' }).click();
    await expect(other).toHaveURL(/\/$/);
    expect(await storedMessages(other)).toBe(0);

    // The model's answer arrives now. Nothing of it is stored, and the erased message and memory
    // are not sent anywhere for extraction.
    model.release();
    await page.waitForTimeout(500);
    expect(model.extractions).toEqual([]);
    expect(await storedMessages(other)).toBe(0);
    expect(await storedMemories(other)).toEqual([]);

    // Asked to carry on, the first tab finds nothing stored and leaves the app.
    await page.getByRole('button', { name: 'Use it here' }).click();
    await expect(page).toHaveURL(/\/start$/);
    await other.close();
  });

  test('skipping the tour while the first reply is being written keeps it skipped', async ({ page }) => {
    await start(page);
    const model = await stubModel(page);
    await page.getByLabel('Message').fill('I live in Lisbon.');
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    await page.getByRole('button', { name: 'Skip tour' }).click();
    await expect(page.locator('.tour')).toHaveCount(0);

    model.release();
    await expect(page.locator('.bubble-meta')).toHaveCount(1);
    await expect(page.locator('.tour')).toHaveCount(0);
  });
});
