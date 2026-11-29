/**
 * A clock that never gives the same millisecond twice.
 *
 * Stored messages are ordered by their timestamp. A message and its reply can be written
 * within one millisecond (a scripted reply needs no network), and two messages with the
 * same timestamp have no defined order: after a reload the reply could appear above the
 * message it answers. Stamping everything from one strictly increasing clock rules that out.
 */
export function monotonicClock(now: () => number = () => Date.now()): () => number {
  let last = Number.NEGATIVE_INFINITY;
  return () => {
    last = Math.max(now(), last + 1);
    return last;
  };
}
