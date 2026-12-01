import { rmSync } from 'node:fs';

/** Removes the run's local database (see `playwright.config.ts`), which holds the test forms. */
export default function teardown(): void {
  const state = process.env.PRIVATMEMO_E2E_STATE;
  if (state) rmSync(state, { recursive: true, force: true });
}
