import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { expect, goTo, inspector, send, skipTour, start, storedMemories, test } from './app';

const MODEL_ID = 'all-MiniLM-L6-v2-q8-mean';
const modelFile = fileURLToPath(
  new URL('../../apps/web/dist/models/all-MiniLM-L6-v2/onnx/model_quantized.onnx', import.meta.url),
);

test.describe('recall by meaning', () => {
  // The model is fetched by `pnpm fetch-model` and built into the app. CI always does both.
  test.skip(!process.env.CI && !existsSync(modelFile), 'run `pnpm fetch-model` and `pnpm build` first');

  test('loads the sentence model from its own origin and finds a memory that shares no word with the question', async ({
    page,
  }) => {
    await start(page);
    await goTo(page, 'How it works');
    await expect(page.getByText('Memories are found by meaning.')).toBeVisible({ timeout: 45_000 });

    await goTo(page, 'Chat');
    await send(page, 'I work as a physician.');
    await skipTour(page);
    await send(page, 'I have two children.');
    await send(page, 'What should a doctor like me read about AI?');

    // "doctor" and "physician" share no word. Only the meaning connects them.
    const used = inspector(page).locator('.insp-item:not(.is-saved)');
    await expect(used).toHaveCount(1);
    await expect(used).toContainText('Works as a physician');
    await expect(inspector(page)).toContainText('Memories were found by meaning');

    // The vectors the model made are what is stored.
    expect(await storedMemories(page)).toEqual([
      { text: 'Works as a physician', status: 'active', model: MODEL_ID },
      { text: 'Has two children', status: 'active', model: MODEL_ID },
    ]);
  });

  test('matches words for a message in a script the model cannot read', async ({ page }) => {
    await start(page);
    await goTo(page, 'How it works');
    await expect(page.getByText('Memories are found by meaning.')).toBeVisible({ timeout: 45_000 });
    await goTo(page, 'Chat');
    await send(page, 'I work as a physician.');
    await skipTour(page);

    // The model is running, and still this turn does not use it.
    await send(page, '私は医者です。今日は何を勉強しましょうか。');
    await expect(inspector(page)).toContainText('Memories were found by matching words');
    // The memory keeps the vector the model made for it.
    expect(await storedMemories(page)).toEqual([
      { text: 'Works as a physician', status: 'active', model: MODEL_ID },
    ]);
  });

  test('a message sent before the model is ready matches words, and leaves the stored vectors alone', async ({
    page,
  }) => {
    await start(page);
    await goTo(page, 'How it works');
    await expect(page.getByText('Memories are found by meaning.')).toBeVisible({ timeout: 45_000 });
    await goTo(page, 'Chat');
    await send(page, 'I work as a physician.');
    await skipTour(page);

    // After a reload the model has to start again. Hold its file back so the next message is certainly first.
    let release: () => void = () => {};
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route('**/model_quantized.onnx', async (route) => {
      await held;
      await route.continue();
    });
    await page.reload();
    await send(page, 'Remind me, do I work as a physician?');
    await expect(inspector(page)).toContainText('Memories were found by matching words');
    expect(await storedMemories(page)).toEqual([
      { text: 'Works as a physician', status: 'active', model: MODEL_ID },
    ]);
    release();
  });
});

test('keeps working by matching words when the model file is not there', async ({ page }) => {
  // A single-page app answers a missing file with its own HTML and status 200.
  await page.route('**/model_quantized.onnx', (route) =>
    route.fulfill({
      status: 200,
      contentType: 'text/html',
      body: '<!doctype html><title>PrivatMemo</title>',
    }),
  );
  await start(page);
  await goTo(page, 'How it works');
  await expect(page.getByText('The sentence model could not be loaded in this browser.')).toBeVisible({
    timeout: 45_000,
  });

  await goTo(page, 'Chat');
  await send(page, 'I live in Lisbon.');
  await skipTour(page);
  await send(page, 'What is the weather in Lisbon like?');
  await expect(inspector(page).locator('.insp-item:not(.is-saved)')).toContainText('Lives in Lisbon');
  await expect(inspector(page)).toContainText('Memories were found by matching words');
});

test.describe('when the model is fetched', () => {
  const modelRequests = (page: import('@playwright/test').Page) => {
    const seen: string[] = [];
    page.on('request', (request) => {
      const path = new URL(request.url()).pathname;
      if (path.startsWith('/models/') || path.endsWith('.wasm') || /\/worker-/.test(path)) seen.push(path);
    });
    return seen;
  };

  test('not on the landing page and not while signing up, only once the app is open', async ({ page }) => {
    const seen = modelRequests(page);
    await page.goto('/');
    await page.getByRole('button', { name: 'Start free' }).first().click();
    await page.getByLabel('First name').fill('Alex');
    await page.waitForLoadState('networkidle');
    expect(seen).toEqual([]);

    await page.getByRole('button', { name: /^Start talking to/ }).click();
    await expect(page.getByLabel('Message')).toBeVisible();
    await expect.poll(() => seen.some((path) => path.startsWith('/models/'))).toBe(true);
  });

  test('not for a returning visitor who only opens the landing page', async ({ page }) => {
    await start(page);
    // Come back later, to the start page, with the profile still stored.
    const returning = await page.context().newPage();
    const seen = modelRequests(returning);
    await returning.goto('/');
    await returning.waitForLoadState('networkidle');
    await expect(
      returning.getByRole('heading', { name: 'A companion that actually remembers you.' }),
    ).toBeVisible();
    expect(seen).toEqual([]);
    await returning.close();
  });
});
