import { readFile } from 'node:fs/promises';
import { expect, goTo, inspector, send, skipTour, start, test } from './app';

test('a new visitor reaches the chat without an account, and Back returns to the start page', async ({
  page,
}) => {
  await start(page);
  await expect(page).toHaveURL(/\/app$/);
  await expect(page.getByText("I don't know anything about you yet")).toBeVisible();

  // The redirect from the form into the app must not trap the Back button.
  await page.goBack();
  await expect(page).toHaveURL(/\/$/);
  await expect(page.getByRole('heading', { name: 'A companion that actually remembers you.' })).toBeVisible();
});

test('remembers a fact, shows what it saved, and replaces it when it changes', async ({ page }) => {
  await start(page);
  await send(page, 'I live in Lisbon.');
  await skipTour(page);
  await expect(inspector(page).locator('.insp-item.is-saved')).toContainText('Lives in Lisbon');
  // No model provider is configured for these tests, and the app says so instead of pretending.
  await expect(page.getByText('This is a scripted reply').first()).toBeVisible();
  await expect(inspector(page)).toContainText('no model answered');

  await send(page, 'I moved to Berlin last month.');
  await expect(inspector(page).locator('.insp-item.is-saved')).toContainText('Berlin');
  await expect(inspector(page).locator('.insp-item.is-saved')).toContainText('Lives in Lisbon');

  await goTo(page, 'Memory');
  await expect(page.locator('.memory-text').filter({ hasText: 'Berlin' })).toBeVisible();
});

test('keeps everything across a reload', async ({ page }) => {
  await start(page);
  await send(page, 'I am vegetarian.');
  await page.reload();
  await expect(page.getByText('I am vegetarian.')).toBeVisible();
  await goTo(page, 'Memory');
  await expect(page.locator('.memory-text').filter({ hasText: /vegetarian/i })).toBeVisible();
});

test('forgets a memory, and can take that back', async ({ page }) => {
  await start(page);
  await send(page, 'I am vegetarian.');
  await skipTour(page);
  await goTo(page, 'Memory');
  const memory = page.locator('.memory-text').filter({ hasText: /vegetarian/i });
  await expect(memory).toBeVisible();

  await page
    .getByRole('button', { name: /^Forget:/ })
    .first()
    .click();
  await expect(memory).toHaveCount(0);

  await page.getByRole('button', { name: /^Undo: restore/ }).click();
  await expect(memory).toBeVisible();
});

test('downloads the memory as a file that another browser can import', async ({ page, browser }) => {
  await start(page, 'Alex');
  await send(page, 'I live in Lisbon.');
  await skipTour(page);
  await goTo(page, 'Memory');
  const downloading = page.waitForEvent('download');
  await page.getByRole('button', { name: 'Download my memory' }).click();
  const file = await (await downloading).path();
  const exported = JSON.parse(await readFile(file, 'utf8')) as { memories: { text: string }[] };
  expect(exported.memories.map((memory) => memory.text)).toContain('Lives in Lisbon');
  // Vectors and Inspector records stay behind; the file holds text.
  expect(JSON.stringify(exported)).not.toContain('"vector"');

  // A second browser profile: nothing in common with the first but the file.
  const other = await (await browser.newContext()).newPage();
  await start(other, 'Sam');
  await goTo(other, 'Memory');
  other.on('dialog', (dialog) => void dialog.accept());
  await other.getByLabel('Import a PrivatMemo export file').setInputFiles(file);
  await expect(other.locator('.memory-text').filter({ hasText: 'Lives in Lisbon' })).toBeVisible();
  await other.context().close();
});

test('erases everything on request and returns to the start page', async ({ page }) => {
  await start(page);
  await send(page, 'I live in Lisbon.');
  await skipTour(page);
  page.on('dialog', (dialog) => void dialog.accept());
  await page.getByRole('button', { name: 'Erase everything on this device' }).click();
  await expect(page).toHaveURL(/\/$/);

  const left = await page.evaluate(async () => (await indexedDB.databases()).length);
  // The database may still exist, but nothing is in it: starting again asks for a name.
  expect(left).toBeLessThanOrEqual(1);
  await page.getByRole('button', { name: 'Start free' }).first().click();
  await expect(page.getByLabel('First name')).toHaveValue('');
});

test('is usable at phone width', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await start(page);
  await expect(page.getByLabel('Message')).toBeInViewport();
  await send(page, 'I live in Lisbon.');
  await expect(page.getByText('I live in Lisbon.')).toBeVisible();
});

test('the watch works: a page that tries to reach another origin fails its test', async ({ page }) => {
  // Expected to fail. The failure comes from the watch in app.ts, which is what this test is for:
  // if the watch ever stopped noticing, this test would pass, and so be reported as a failure.
  test.fail();
  await start(page);
  await page.evaluate(() => fetch('https://example.com/').catch(() => undefined));
  await page.waitForTimeout(200);
});
