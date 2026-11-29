// Downloads the public dataset the benchmark runs on into benchmark/data/.
//
// The data is not part of this repository and is not redistributed by it: LoCoMo is licensed
// CC BY-NC 4.0 by its authors. The file is pinned to one upstream commit and checked against
// the size and SHA-256 in benchmark/data.manifest.json.
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { fetchPinned, inside } from './download.mjs';

const manifest = JSON.parse(
  await readFile(new URL('../benchmark/data.manifest.json', import.meta.url), 'utf8'),
);
const data = fileURLToPath(new URL('../benchmark/data/', import.meta.url));
const target = inside(data, manifest.name);
const files = manifest.files.map((file) => ({ file, destination: inside(target, file.path) }));

let fetched = 0;
for (const { file, destination } of files) {
  // The commit is named once, in the manifest's `revision`, and the address is built from it.
  const url = `${manifest.source}/${manifest.revision}/${file.from}`;
  if (await fetchPinned(url, destination, file)) {
    fetched += 1;
    console.log(`fetched ${file.path} (${(file.bytes / 1048576).toFixed(1)} MiB)`);
  }
}
console.log(
  fetched === 0
    ? `${manifest.name}: already present and verified`
    : `${manifest.name}: ${fetched} file(s) downloaded and verified (${manifest.licence}, ${manifest.homepage})`,
);
