// Downloads the sentence-embedding model into public/models/, where the app serves it
// from its own origin. Every file is pinned to one upstream revision and checked against
// the size and SHA-256 in model.manifest.json, so a changed or truncated file is never used.
//
// The model is not committed to the repository: it is 22 MiB of weights that belong to
// their authors. Without it the app still works and recalls memories by word matching.
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { fetchPinned, inside } from './download.mjs';

const manifest = JSON.parse(await readFile(new URL('../model.manifest.json', import.meta.url), 'utf8'));
const models = fileURLToPath(new URL('../public/models/', import.meta.url));
const target = inside(models, manifest.name);

// Checked for every entry before anything is fetched: a manifest that points elsewhere changes nothing.
const files = manifest.files.map((file) => ({ file, destination: inside(target, file.path) }));

let fetched = 0;
for (const { file, destination } of files) {
  const url = `${manifest.source}/resolve/${manifest.revision}/${file.path}`;
  if (await fetchPinned(url, destination, file)) {
    fetched += 1;
    console.log(`fetched ${file.path} (${(file.bytes / 1048576).toFixed(1)} MiB)`);
  }
}
console.log(
  fetched === 0
    ? `${manifest.name}: already present and verified`
    : `${manifest.name}: ${fetched} file(s) downloaded and verified`,
);
