// Downloads the sentence-embedding model into public/models/, where the app serves it
// from its own origin. Every file is pinned to one upstream revision and checked against
// the size and SHA-256 in model.manifest.json, so a changed or truncated file is never used.
//
// The model is not committed to the repository: it is 22 MiB of weights that belong to
// their authors. Without it the app still works and recalls memories by word matching.
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const manifest = JSON.parse(await readFile(new URL('../model.manifest.json', import.meta.url), 'utf8'));
const target = new URL(`../public/models/${manifest.name}/`, import.meta.url);

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

async function isPresent(file) {
  try {
    const bytes = await readFile(new URL(file.path, target));
    return bytes.length === file.bytes && sha256(bytes) === file.sha256;
  } catch {
    return false;
  }
}

async function download(file) {
  const url = `${manifest.source}/resolve/${manifest.revision}/${file.path}`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  const bytes = Buffer.from(await response.arrayBuffer());

  if (bytes.length !== file.bytes) {
    throw new Error(`${file.path}: expected ${file.bytes} bytes, received ${bytes.length}`);
  }
  const digest = sha256(bytes);
  if (digest !== file.sha256) {
    throw new Error(`${file.path}: checksum mismatch, expected ${file.sha256}, received ${digest}`);
  }

  // Written under a temporary name first, so an interrupted run never leaves a half-written file in place.
  const destination = fileURLToPath(new URL(file.path, target));
  await mkdir(dirname(destination), { recursive: true });
  await writeFile(`${destination}.part`, bytes);
  await rename(`${destination}.part`, destination);
}

let fetched = 0;
for (const file of manifest.files) {
  if (await isPresent(file)) continue;
  await rm(new URL(file.path, target), { force: true });
  await download(file);
  fetched += 1;
  console.log(`fetched ${file.path} (${(file.bytes / 1048576).toFixed(1)} MiB)`);
}
console.log(
  fetched === 0
    ? `${manifest.name}: already present and verified`
    : `${manifest.name}: ${fetched} file(s) downloaded and verified`,
);
