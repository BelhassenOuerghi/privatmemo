import type { ApiClient } from '../src/lib/api';

/**
 * The access-pass part of an API client, for tests that are not about it: this browser holds a pass,
 * and the form and its deletion succeed without a server.
 */
export const HAS_PASS: Pick<
  ApiClient,
  'requestAccess' | 'deleteAccess' | 'finishDeletions' | 'hasPass' | 'onPassChange'
> = {
  requestAccess: async () => ({ ok: true, messagesPerDay: 20 }),
  deleteAccess: async () => 'none',
  finishDeletions: async () => {},
  hasPass: () => true,
  onPassChange: () => () => {},
};
