// Downloads the sentence-embedding model into public/models/, where the app serves it
// from its own origin. Every file is pinned to one upstream revision and checked against
// the size and SHA-256 in model.manifest.json, so a changed or truncated file is never used.
//
// The model is not committed to the repository: it is 22 MiB of weights that belong to
// their authors. Without it the app still works and recalls memories by word matching.
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const manifest = JSON.parse(await readFile(new URL('../model.manifest.json', import.meta.url), 'utf8'));
const models = fileURLToPath(new URL('../public/models/', import.meta.url));
const target = resolve(models, manifest.name);

/** The place a manifest entry is written to. Anything that would land outside the model's folder is refused. */
function destinationOf(file) {
  const destination = resolve(target, file.path);
  const inside = (parent, child) => {
    const path = relative(parent, child);
    return (
      path !== '' && !path.startsWith('..') && !path.includes(`..${sep}`) && resolve(parent, path) === child
    );
  };
  if (!inside(models, target) || !inside(target, destination)) {
    throw new Error(`The manifest points outside the model folder: ${manifest.name}/${file.path}`);
  }
  return destination;
}

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

async function isPresent(file) {
  try {
    const bytes = await readFile(destinationOf(file));
    return bytes.length === file.bytes && sha256(bytes) === file.sha256;
  } catch {
    return false;
  }
}

async function download(file) {
  const url = `${manifest.source}/resolve/${manifest.revision}/${file.path}`;
  const response = await fetch(url).catch((error) => {
    throw new Error(`${url} could not be fetched: ${error.cause?.message ?? error.message}`);
  });
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  const bytes = Buffer.from(await response.arrayBuffer());

  if (bytes.length !== file.bytes) {
    throw new Error(`${file.path}: expected ${file.bytes} bytes, received ${bytes.length}`);
  }
  const digest = sha256(bytes);
  if (digest !== file.sha256) {
    throw new Error(`${file.path}: checksum mismatch, expected ${file.sha256}, received ${digest}`);
  }

  // Written under a temporary name and then renamed over the old file, so neither an interrupted run
  // nor a failed download ever leaves a missing or half-written file in place.
  const destination = destinationOf(file);
  await mkdir(dirname(destination), { recursive: true });
  await writeFile(`${destination}.part`, bytes);
  await rename(`${destination}.part`, destination);
}

let fetched = 0;
for (const file of manifest.files) {
  destinationOf(file);
  if (await isPresent(file)) continue;
  await download(file);
  fetched += 1;
  console.log(`fetched ${file.path} (${(file.bytes / 1048576).toFixed(1)} MiB)`);
}
console.log(
  fetched === 0
    ? `${manifest.name}: already present and verified`
    : `${manifest.name}: ${fetched} file(s) downloaded and verified`,
);
