// Fails when a tracked file is larger than the limit.
//
// Model weights and other downloads are fetched by scripts and never committed. This check
// exists because one was committed by accident once: a 22 MiB model went in with `git add -A`
// on a branch where its directory was not yet ignored.
import { execFileSync } from 'node:child_process';
import { statSync } from 'node:fs';

const LIMIT_BYTES = 1024 * 1024;

const tracked = execFileSync('git', ['ls-files', '-z'], { encoding: 'utf8' }).split('\0').filter(Boolean);
const large = tracked
  .map((file) => ({ file, bytes: statSync(file, { throwIfNoEntry: false })?.size ?? 0 }))
  .filter(({ bytes }) => bytes > LIMIT_BYTES);

if (large.length > 0) {
  console.error('Tracked files larger than 1 MiB. Fetch them with a script instead of committing them:');
  for (const { file, bytes } of large) console.error(`  ${(bytes / 1048576).toFixed(1)} MiB  ${file}`);
  process.exit(1);
}
console.log(`${tracked.length} tracked files, none larger than 1 MiB`);
