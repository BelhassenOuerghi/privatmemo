import { defineConfig, devices } from '@playwright/test';

const PORT = 8799;

/**
 * Browser tests against the app as it is deployed: the built web app, served by the Worker
 * under `wrangler dev`, with its real security headers. Build first (`pnpm build`), and run
 * `pnpm fetch-model` if the tests for recall by meaning should run.
 *
 * No model provider is configured here, so replies are the scripted ones unless a test puts a
 * stand-in model in front of the page. Everything else is real: storage, the memory engine,
 * the sentence model, the Content-Security-Policy.
 */
export default defineConfig({
  testDir: './tests',
  // The app keeps its data in the browser and every test gets a fresh profile, so tests cannot affect each other.
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: 0,
  reporter: process.env.CI ? [['github'], ['list']] : 'list',
  timeout: 60_000,
  use: {
    baseURL: `http://localhost:${PORT}`,
    trace: 'retain-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    command: `pnpm --filter @privatmemo/api exec wrangler dev --port ${PORT}`,
    url: `http://localhost:${PORT}/api/health`,
    reuseExistingServer: !process.env.CI,
    timeout: 90_000,
  },
});
