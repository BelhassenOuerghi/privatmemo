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
 *
 * The deployed Worker reaches Workers AI through a binding, which has no local version. `--local`
 * keeps the server from connecting to Cloudflare, so the tests need no account. The three model ids
 * are emptied on the command line, which wins over `apps/api/.dev.vars`: no provider is used here,
 * whatever keys a developer keeps in that file, so the tests never depend on a model's answer.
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
    command: `pnpm --filter @privatmemo/api exec wrangler dev --local --var GROQ_MODEL: --var WORKERS_AI_MODEL: --var OPENROUTER_MODEL: --port ${PORT}`,
    url: `http://localhost:${PORT}/api/health`,
    reuseExistingServer: !process.env.CI,
    timeout: 90_000,
  },
});
