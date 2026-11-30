/** The PrivatMemo mark: three memories and the links between them. */
export function Logo({ size = 26, color = '#9CC0F5' }: { size?: number; color?: string }) {
  return (
    <svg
      viewBox="0 0 24 24"
      width={size}
      height={size}
      fill="none"
      stroke={color}
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <circle cx="6" cy="7" r="2.4" />
      <circle cx="18" cy="9" r="2.4" />
      <circle cx="11" cy="18" r="2.4" />
      <path d="M8.3 7.6l7.4 1M7 9.2l3 6.6M16.6 11l-4.2 5.2" />
    </svg>
  );
}

export const REPOSITORY_URL = 'https://github.com/BelhassenOuerghi/privatmemo';
/**
 * Where the measured results are. The app links to them and repeats none of their figures, which
 * a test checks. What the pages say about them in words is not tied to the files by anything:
 * when the results change, the sentences on the About and landing pages have to be read again.
 */
export const BENCHMARK_RESULTS_URL = `${REPOSITORY_URL}/blob/main/apps/web/benchmark/RESULTS.md`;
export const RANKER_RESULTS_URL = `${REPOSITORY_URL}/blob/main/research/ranker/RESULTS.md`;
export const SALIENCE_RESULTS_URL = `${REPOSITORY_URL}/blob/main/research/salience/RESULTS.md`;
export const PRIVATRAG_URL = 'https://kertus.ai/privatrag';

/** The one place the author and the related product are named. */
export function Credit() {
  return (
    <>
      Built by Belhassen Ouerghi, founder of Kertus AI, the company behind{' '}
      <a href={PRIVATRAG_URL}>PrivatRAG</a>
    </>
  );
}

export function initialOf(name: string): string {
  return (name.trim().charAt(0) || '?').toUpperCase();
}
