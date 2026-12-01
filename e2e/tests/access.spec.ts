import { expect, goTo, grabCredits, inspector, send, skipTour, start, test } from './app';

const form = (page: import('@playwright/test').Page) =>
  page.getByRole('form', { name: 'Get replies from a real language model' });

const storedPass = (page: import('@playwright/test').Page) =>
  page.evaluate(() => localStorage.getItem('privatmemo.pass'));

test('the app works before the form, and sends nothing to a model', async ({ page }) => {
  const toModel: string[] = [];
  page.on('request', (request) => {
    if (/\/api\/(chat|extract)$/.test(new URL(request.url()).pathname)) toModel.push(request.url());
  });
  await start(page);
  await expect(form(page)).toBeVisible();

  await send(page, 'I live in Lisbon.');
  await skipTour(page);
  await expect(page.getByText('This is a scripted reply').first()).toBeVisible();
  await expect(inspector(page)).toContainText('Nothing was sent');
  await expect(inspector(page).locator('.insp-item.is-saved')).toContainText('Lives in Lisbon');
  expect(toModel).toEqual([]);
});

test('the button is clickable only once the three answers are filled', async ({ page }) => {
  await start(page);
  const button = form(page).getByRole('button', { name: 'Grab your free credits' });
  await expect(button).toBeDisabled();

  await form(page).getByLabel('Email').fill('not an address');
  await form(page).getByLabel('How did you hear about PrivatMemo?').fill('A colleague');
  await form(page).getByLabel('What would you like to test?').fill('Memory recall');
  await expect(button).toBeDisabled();

  await form(page).getByLabel('Email').fill('visitor@example.org');
  await expect(button).toBeEnabled();
  await form(page).getByLabel('What would you like to test?').fill(' ');
  await expect(button).toBeDisabled();
});

test('the form gives this browser a pass, which the server knows and counts', async ({ page }) => {
  await start(page);
  await grabCredits(page);
  expect(await storedPass(page)).toMatch(/^[A-Za-z0-9_-]{43}$/);
  await expect(page.getByLabel('Message')).toBeVisible();

  await goTo(page, 'Usage');
  const left = page.locator('.stat').filter({ hasText: 'Model messages left today' });
  await expect(left.locator('strong')).toHaveText('20');

  // No model is configured on the test server, so this message is sent and refused there, and the
  // pass gets it back: what is counted is what a model served.
  await goTo(page, 'Chat');
  await send(page, 'I live in Lisbon.');
  await skipTour(page);
  await expect(inspector(page)).toContainText('no model answered');
  await goTo(page, 'Usage');
  await expect(left.locator('strong')).toHaveText('20');
});

test('deleting the answers forgets the pass, and the form comes back', async ({ page }) => {
  await start(page);
  await grabCredits(page);
  await goTo(page, 'Usage');
  page.on('dialog', (dialog) => void dialog.accept());
  await page.getByRole('button', { name: 'Delete my answers' }).click();
  await expect(page.getByText(/^Deleted\. This browser has no free credits any more/)).toBeVisible();
  expect(await storedPass(page)).toBeNull();

  await goTo(page, 'Chat');
  await expect(form(page)).toBeVisible();
});

test('a pass the server no longer knows is dropped, and the form comes back', async ({ page }) => {
  await start(page);
  await page.evaluate(() => localStorage.setItem('privatmemo.pass', 'x'.repeat(43)));
  await page.reload();
  await expect(form(page)).toBeVisible();
  expect(await storedPass(page)).toBeNull();
});
