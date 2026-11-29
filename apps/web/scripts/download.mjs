// Downloading a pinned file: fetch it, check its size and SHA-256, and only then put it in
// place. Shared by the scripts that fetch the embedding model and the benchmark data.
import { createHash } from 'node:crypto';
import { mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { dirname, relative, resolve, sep } from 'node:path';

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

/** Where `path` lands under `folder`. Anything that would land outside the folder is refused. */
export function inside(folder, path) {
  const destination = resolve(folder, path);
  const within = relative(folder, destination);
  if (
    within === '' ||
    within.startsWith('..') ||
    within.includes(`..${sep}`) ||
    resolve(folder, within) !== destination
  ) {
    throw new Error(`The manifest points outside its folder: ${path}`);
  }
  return destination;
}

/** True when the file is there with the pinned size and checksum. */
export async function isPresent(destination, { bytes, sha256: expected }) {
  try {
    const content = await readFile(destination);
    return content.length === bytes && sha256(content) === expected;
  } catch {
    return false;
  }
}

/**
 * Downloads `url` to `destination` unless a verified copy is already there. The download is
 * written under a temporary name and renamed over the old file, so neither an interrupted
 * run nor a failed download ever leaves a missing or half-written file in place.
 * Returns true when something was downloaded.
 */
export async function fetchPinned(url, destination, pinned) {
  if (await isPresent(destination, pinned)) return false;

  const response = await fetch(url).catch((error) => {
    throw new Error(`${url} could not be fetched: ${error.cause?.message ?? error.message}`);
  });
  if (!response.ok) throw new Error(`${url} answered ${response.status}`);
  const content = Buffer.from(await response.arrayBuffer());

  if (content.length !== pinned.bytes) {
    throw new Error(`${url}: expected ${pinned.bytes} bytes, received ${content.length}`);
  }
  const digest = sha256(content);
  if (digest !== pinned.sha256) {
    throw new Error(`${url}: checksum mismatch, expected ${pinned.sha256}, received ${digest}`);
  }

  await mkdir(dirname(destination), { recursive: true });
  await writeFile(`${destination}.part`, content);
  await rename(`${destination}.part`, destination);
  return true;
}
