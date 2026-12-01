import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { defineConfig, devices } from '@playwright/test';

const PORT = 8799;

// A fresh local database and counters for every run, apart from the ones `pnpm dev` uses, so test
// forms neither pile up there nor reach the day's limit on forms after many runs. The folder is made
// once: workers load this file again, and find it in the environment they inherit. `teardown.ts`
// removes it after the run.
process.env.PRIVATMEMO_E2E_STATE ??= mkdtempSync(join(tmpdir(), 'privatmemo-e2e-'));
const STATE = process.env.PRIVATMEMO_E2E_STATE;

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
 *
 * The access form is real: its answers go to a local copy of the database, made new for each run in a
 * temporary folder, whose tables are created first. Many tests send the form from the same address,
 * so the limit per network is raised here.
 */
export default defineConfig({
  testDir: './tests',
  globalTeardown: './teardown.ts',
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
    command: [
      `pnpm --filter @privatmemo/api exec wrangler d1 migrations apply DB --local --persist-to ${STATE}`,
      `pnpm --filter @privatmemo/api exec wrangler dev --local --persist-to ${STATE} --var GROQ_MODEL: --var WORKERS_AI_MODEL: --var OPENROUTER_MODEL: --var DAILY_FORMS_PER_NETWORK:100000 --port ${PORT}`,
    ].join(' && '),
    url: `http://localhost:${PORT}/api/health`,
    // Outside CI a server already on this port is used as it is: without the fresh folder or the
    // raised limit on forms. Stop it first for a run like CI's.
    reuseExistingServer: !process.env.CI,
    timeout: 90_000,
  },
});
