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
  test('erasing in one tab while a reply is being written in the other leaves nothing behind', async ({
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

    // Hold the first tab's next reply open, so the erase arrives in the middle of it.
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route('**/api/chat', async (route) => {
      await held;
      await route.continue();
    });
    await page.getByLabel('Message').fill('I moved to Berlin last month.');
    await page.getByRole('button', { name: 'Send', exact: true }).click();
    await expect(page.getByText('I moved to Berlin last month.')).toBeVisible();

    other.on('dialog', (dialog) => void dialog.accept());
    await other.getByRole('button', { name: 'Erase everything on this device' }).click();
    // The erase waits its turn: while the reply is still open, everything is still there.
    await other.waitForTimeout(300);
    expect(await storedMessages(other)).toBeGreaterThan(0);

    release();
    // The reply finishes first, then the erase runs, so the erase is what remains.
    await expect(other).toHaveURL(/\/$/);
    // The first tab is told, finds nothing stored, and leaves the app too.
    await expect(page).toHaveURL(/\/start$/);
    expect(await storedMessages(page)).toBe(0);
    expect(await storedMemories(page)).toEqual([]);
    await other.close();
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
