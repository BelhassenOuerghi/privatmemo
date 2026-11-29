import { PINNED_FILES, type PinnedFile, SENTENCE_MODEL } from './model';
import type { ModelFiles } from './sentenceEncoder';

type FetchLike = (url: string) => Promise<Response>;

const hex = (buffer: ArrayBuffer) =>
  Array.from(new Uint8Array(buffer), (byte) => byte.toString(16).padStart(2, '0')).join('');

/**
 * Fetches one model file and checks it against the size and SHA-256 pinned in the manifest.
 *
 * The check matters for more than tampering. The app is a single-page app, so a request for
 * a file that is not there is answered with the app's HTML and status 200; and a download
 * can be cut short and cached. Either would otherwise be handed to the runtime as a model.
 */
export async function fetchVerified(
  fetchImpl: FetchLike,
  base: string,
  file: PinnedFile,
): Promise<Uint8Array> {
  const response = await fetchImpl(`${base}${file.path}`);
  if (!response.ok) throw new Error(`${file.path}: the server answered ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.length !== file.bytes) {
    throw new Error(`${file.path}: expected ${file.bytes} bytes, received ${bytes.length}`);
  }
  if (hex(await crypto.subtle.digest('SHA-256', bytes)) !== file.sha256) {
    throw new Error(`${file.path}: the checksum does not match`);
  }
  return bytes;
}

const pinned = (path: string): PinnedFile => {
  const file = PINNED_FILES.find((candidate) => candidate.path === path);
  if (!file) throw new Error(`${path} is not in the model manifest`);
  return file;
};

/** Downloads the three model files from the app's own origin, verified, ready for the encoder. */
export async function fetchModelFiles(fetchImpl: FetchLike, base: string): Promise<ModelFiles> {
  const [model, tokenizer, tokenizerConfig] = await Promise.all(
    [SENTENCE_MODEL.files.model, SENTENCE_MODEL.files.tokenizer, SENTENCE_MODEL.files.tokenizerConfig].map(
      (path) => fetchVerified(fetchImpl, base, pinned(path)),
    ),
  );
  const json = (bytes: Uint8Array | undefined) => JSON.parse(new TextDecoder().decode(bytes)) as object;
  if (!model) throw new Error('the model file is missing');
  return { model, tokenizer: json(tokenizer), tokenizerConfig: json(tokenizerConfig) };
}
