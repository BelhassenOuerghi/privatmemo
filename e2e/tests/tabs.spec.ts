import type { Page } from '@playwright/test';
import { expect, goTo, send, skipTour, start, storedMemories, test } from './app';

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

test.describe('two tabs of the same browser', () => {
  /** Holds a page's next reply open until the returned function is called. */
  async function holdReply(page: Page) {
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route('**/api/chat', async (route) => {
      await held;
      await route.continue();
    });
    return () => release();
  }

  test('erasing in one tab takes effect at once, and a reply being written in the other does not come back', async ({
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

    const release = await holdReply(page);
    await page.getByLabel('Message').fill('I moved to Berlin last month.');
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    await expect(page.getByText('I moved to Berlin last month.')).toBeVisible();

    // The erase does not wait for that reply.
    other.on('dialog', (dialog) => void dialog.accept());
    await other.getByRole('button', { name: 'Erase everything on this device' }).click();
    await expect(other).toHaveURL(/\/$/);
    expect(await storedMessages(other)).toBe(0);

    // The reply arrives afterwards. It belongs to data that no longer exists, so it is not stored.
    release();
    await expect(page).toHaveURL(/\/start$/);
    expect(await storedMessages(page)).toBe(0);
    expect(await storedMemories(page)).toEqual([]);
    await other.close();
  });

  test('an erase is carried out even if its tab is closed straight afterwards', async ({ page, context }) => {
    await start(page);
    await send(page, 'I live in Lisbon.');
    await skipTour(page);
    const other = await context.newPage();
    await other.goto('/app');
    await expect(other.getByText('I live in Lisbon.')).toBeVisible();

    const release = await holdReply(page);
    await page.getByLabel('Message').fill('I moved to Berlin last month.');
    await page.getByRole('button', { name: 'Send', exact: true }).click();

    other.on('dialog', (dialog) => void dialog.accept());
    await other.getByRole('button', { name: 'Erase everything on this device' }).click();
    await expect(other).toHaveURL(/\/$/);
    await other.close();

    release();
    await expect(page).toHaveURL(/\/start$/);
    expect(await storedMessages(page)).toBe(0);
  });

  test('Undo disappears, and restores nothing, once another tab has erased everything', async ({
    page,
    context,
  }) => {
    await start(page);
    await send(page, 'I am vegetarian.');
    await skipTour(page);
    await goTo(page, 'Memory');
    await page
      .getByRole('button', { name: /^Forget:/ })
      .first()
      .click();
    await expect(page.getByRole('button', { name: /^Undo: restore/ })).toBeVisible();

    const other = await context.newPage();
    await other.goto('/app');
    other.on('dialog', (dialog) => void dialog.accept());
    await other.getByRole('button', { name: 'Erase everything on this device' }).click();
    await expect(other).toHaveURL(/\/$/);

    await expect(page).toHaveURL(/\/start$/);
    expect(await storedMemories(page)).toEqual([]);
    await other.close();
  });

  test('skipping the tour while the first reply is being written keeps it skipped', async ({ page }) => {
    await start(page);
    const release = await holdReply(page);
    await page.getByLabel('Message').fill('I live in Lisbon.');
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    await page.getByRole('button', { name: 'Skip tour' }).click();
    await expect(page.locator('.tour')).toHaveCount(0);

    release();
    await expect(page.locator('.bubble-meta')).toHaveCount(1);
    await expect(page.locator('.tour')).toHaveCount(0);
  });

  test('a memory forgotten in one tab disappears from the other without a reload', async ({
    page,
    context,
  }) => {
    await start(page);
    await send(page, 'I am vegetarian.');
    await skipTour(page);
    await goTo(page, 'Memory');
    const here = page.locator('.memory-text').filter({ hasText: /vegetarian/i });
    await expect(here).toBeVisible();

    const other = await context.newPage();
    await other.goto('/app/memory');
    await other
      .getByRole('button', { name: /^Forget:/ })
      .first()
      .click();
    await expect(other.locator('.memory-text')).toHaveCount(0);

    await expect(here).toHaveCount(0);
    await other.close();
  });

  test('a message sent in one tab shows up in the other', async ({ page, context }) => {
    await start(page);
    const other = await context.newPage();
    await other.goto('/app');
    await expect(other.getByLabel('Message')).toBeVisible();

    await send(page, 'I live in Lisbon.');
    await expect(other.getByText('I live in Lisbon.')).toBeVisible();
    await other.close();
  });
});
