import type { Page } from '@playwright/test';
import { expect, goTo, grabCredits, inspector, send, skipTour, start, test } from './app';

const form = (page: Page) => page.getByRole('form', { name: 'Get replies from a real language model' });

const stored = (page: Page, key: string) => page.evaluate((name) => localStorage.getItem(name), key);
const PASS = 'privatmemo.pass';
const TO_DELETE = 'privatmemo.passes-to-delete';

/** Whether the server still knows a pass, asked the way the app asks. */
async function serverKnows(page: Page, pass: string): Promise<boolean> {
  const response = await page.request.get('/api/health', { headers: { authorization: `Bearer ${pass}` } });
  const body = (await response.json()) as { access: { pass: { valid: boolean } } };
  return body.access.pass.valid;
}

test('before the form, nothing the visitor writes is sent, and no pass is asked for', async ({ page }) => {
  const toServer: string[] = [];
  page.on('request', (request) => {
    const url = new URL(request.url());
    if (url.pathname.startsWith('/api/'))
      toServer.push(`${request.method()} ${url.pathname} ${request.headers().authorization ?? '-'}`);
  });
  await start(page);
  await expect(form(page)).toBeVisible();

  await send(page, 'I live in Lisbon.');
  await skipTour(page);
  await expect(page.getByText('This is a scripted reply').first()).toBeVisible();
  await expect(inspector(page)).toContainText('Nothing was sent');
  await expect(inspector(page).locator('.insp-item.is-saved')).toContainText('Lives in Lisbon');
  // Only the status check, when the app opens: no message, no extraction, no pass.
  expect(toServer.length).toBeGreaterThan(0);
  expect(new Set(toServer)).toEqual(new Set(['GET /api/health -']));
});

test('the button is clickable only once the three answers are filled, and says why until then', async ({
  page,
}) => {
  await start(page);
  const button = form(page).getByRole('button', { name: 'Grab your free credits' });
  await expect(button).toBeDisabled();
  await expect(form(page)).toContainText('Fill in all three');

  await form(page).getByLabel('Email').fill('not an address');
  await form(page).getByLabel('How did you hear about PrivatMemo?').fill('A colleague');
  await form(page).getByLabel('What would you like to test?').fill('Memory recall');
  await expect(button).toBeDisabled();

  await form(page).getByLabel('Email').fill('visitor@example.org');
  await expect(button).toBeEnabled();
  await form(page).getByLabel('What would you like to test?').fill(' ');
  await expect(button).toBeDisabled();

  // An address the server accepts is not blocked by the browser's own, stricter check.
  await form(page).getByLabel('What would you like to test?').fill('Memory recall');
  await form(page).getByLabel('Email').fill('josé@example.org');
  await button.click();
  await expect(form(page)).toBeHidden();
});

test('the form gives this browser a pass, which the server knows', async ({ page }) => {
  await start(page);
  await grabCredits(page);
  const pass = await stored(page, PASS);
  expect(pass).toMatch(/^[A-Za-z0-9_-]{43}$/);
  expect(await serverKnows(page, pass ?? '')).toBe(true);
  await expect(page.getByLabel('Message')).toBeVisible();
  await expect(page.locator('.sidebar-card strong')).toHaveText('20 of 20');

  await goTo(page, 'Usage');
  const left = page.locator('.stat').filter({ hasText: 'Model messages left today' });
  await expect(left.locator('strong')).toHaveText('20');
});

test('deleting the answers forgets the pass on both sides, and the form comes back', async ({ page }) => {
  await start(page);
  await grabCredits(page);
  const pass = (await stored(page, PASS)) ?? '';
  await goTo(page, 'Usage');
  page.on('dialog', (dialog) => void dialog.accept());
  await page.getByRole('button', { name: 'Delete my answers' }).click();
  await expect(page.getByText(/^Deleted\. This browser has no free credits any more/)).toBeVisible();
  expect(await stored(page, PASS)).toBeNull();
  expect(await serverKnows(page, pass)).toBe(false);

  await goTo(page, 'Chat');
  await expect(form(page)).toBeVisible();
});

test('erasing everything deletes the answers on the server too', async ({ page }) => {
  await start(page);
  await grabCredits(page);
  const pass = (await stored(page, PASS)) ?? '';
  page.on('dialog', (dialog) => void dialog.accept());
  await page.getByRole('button', { name: 'Erase everything on this device' }).click();
  await expect(page).toHaveURL(/\/$/);
  expect(await stored(page, PASS)).toBeNull();
  await expect.poll(() => serverKnows(page, pass)).toBe(false);
  await expect.poll(() => stored(page, TO_DELETE)).toBeNull();
});

test('an erase while the server cannot be reached stops using the pass, and deletes it on the next visit', async ({
  page,
}) => {
  await start(page);
  await grabCredits(page);
  const pass = (await stored(page, PASS)) ?? '';
  await page.route('**/api/access', (route) =>
    route.request().method() === 'DELETE' ? route.abort() : route.continue(),
  );
  page.on('dialog', (dialog) => void dialog.accept());
  await page.getByRole('button', { name: 'Erase everything on this device' }).click();
  await expect(page).toHaveURL(/\/$/);
  // Gone from use at once, kept aside only to be deleted.
  expect(await stored(page, PASS)).toBeNull();
  await expect.poll(() => stored(page, TO_DELETE)).toBe(pass);
  expect(await serverKnows(page, pass)).toBe(true);

  // Someone starting afresh on this browser gets the form, not the previous visitor's pass.
  await page.unroute('**/api/access');
  await page.reload();
  await expect.poll(() => stored(page, TO_DELETE)).toBeNull();
  expect(await serverKnows(page, pass)).toBe(false);
  await start(page, 'Sam');
  await expect(form(page)).toBeVisible();
});

test('a pass the server no longer knows is dropped, and the form comes back', async ({ page }) => {
  await start(page);
  await page.evaluate((key) => localStorage.setItem(key, 'x'.repeat(43)), PASS);
  await page.reload();
  await expect(form(page)).toBeVisible();
  expect(await stored(page, PASS)).toBeNull();
});

test('a tab that takes over shows the pass another tab got meanwhile', async ({ page, context }) => {
  await start(page);
  const other = await context.newPage();
  await other.goto('/app');
  await expect(page.getByRole('heading', { name: 'PrivatMemo is open in another tab.' })).toBeVisible();
  await grabCredits(other);

  await page.getByRole('button', { name: 'Use it here' }).click();
  await expect(form(page)).toBeHidden();
  await expect(page.locator('.sidebar-card strong')).toHaveText('20 of 20');
  await other.close();
});
