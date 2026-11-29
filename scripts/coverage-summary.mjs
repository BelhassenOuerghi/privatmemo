#!/usr/bin/env node
/**
 * Turns Vitest's `coverage/coverage-summary.json` into a Markdown table.
 * CI writes the result to the job summary and to a comment on the pull request,
 * so coverage is visible in review without downloading an artifact.
 */
import { readFileSync } from 'node:fs';
import { relative } from 'node:path';

const file = process.argv[2] ?? 'coverage/coverage-summary.json';

let summary;
try {
  summary = JSON.parse(readFileSync(file, 'utf8'));
} catch {
  console.log('## Test coverage\n\nNo coverage report was produced (there are no tests yet).');
  process.exit(0);
}

const pct = (metric) => (metric.total === 0 ? 'n/a' : `${metric.pct.toFixed(1)}%`);
const row = (name, entry) =>
  `| ${name} | ${pct(entry.statements)} | ${pct(entry.branches)} | ${pct(entry.functions)} | ${pct(entry.lines)} |`;

const files = Object.entries(summary)
  .filter(([name]) => name !== 'total')
  .map(([name, entry]) => [relative(process.cwd(), name), entry])
  .sort(([a], [b]) => a.localeCompare(b));

const lines = [
  '## Test coverage',
  '',
  '| File | Statements | Branches | Functions | Lines |',
  '| --- | --- | --- | --- | --- |',
  row('**All files**', summary.total),
  ...files.map(([name, entry]) => row(`\`${name}\``, entry)),
];

console.log(lines.join('\n'));
