import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vitest/config';

/**
 * One test run for the whole repository, so there is a single coverage report.
 * Tests live next to the code they cover, in each package's `test/` folder.
 */
export default defineConfig({
  resolve: {
    alias: {
      // `cloudflare:workers` only exists inside the Workers runtime. Tests run in Node against a stand-in.
      'cloudflare:workers': fileURLToPath(
        new URL('./apps/api/test/stubs/cloudflare-workers.ts', import.meta.url),
      ),
    },
  },
  test: {
    include: ['packages/*/test/**/*.test.ts', 'apps/*/test/**/*.test.{ts,tsx}'],
    passWithNoTests: true,
    coverage: {
      provider: 'v8',
      reporter: ['text', 'json-summary', 'lcov'],
      reportsDirectory: 'coverage',
      include: ['packages/*/src/**/*.{ts,tsx}', 'apps/*/src/**/*.{ts,tsx}'],
      exclude: ['**/*.d.ts', 'packages/*/src/index.ts', '**/main.tsx'],
    },
  },
});
