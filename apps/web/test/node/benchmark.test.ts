/**
 * Checks the benchmark against the real dataset. The data is not in the repository: locally
 * these tests are skipped until `pnpm fetch-benchmark-data` has been run; in CI the data is
 * fetched first, and missing data is a failure.
 */
import { access, readFile } from 'node:fs/promises';
import { describe, expect, it } from 'vitest';
import { parseLocomo } from '../../benchmark/locomo';
import { outcomeAt } from '../../benchmark/metrics';
import { bm25, recentWindow } from '../../benchmark/retrievers';

const file = new URL('../../benchmark/data/locomo/locomo10.json', import.meta.url);
const present = await access(file).then(
  () => true,
  () => false,
);

describe('the benchmark data', () => {
  it('is present whenever the tests run in CI', () => {
    if (process.env.CI) expect(present, 'run `pnpm fetch-benchmark-data` before the tests').toBe(true);
  });
});

describe.skipIf(!present)('the dataset as this benchmark reads it', () => {
  const load = async () => parseLocomo(JSON.parse(await readFile(file, 'utf8')));

  it('has the conversations, turns and questions the results are reported on', async () => {
    const { conversations, excluded } = await load();
    const turns = conversations.flatMap((conversation) => conversation.turns);
    const questions = conversations.flatMap((conversation) => conversation.questions);
    expect(conversations).toHaveLength(10);
    expect(turns).toHaveLength(5882);
    expect(questions).toHaveLength(1979);
    // Two ids written with a slip (a stray colon, a leading zero) are put right; one entry cannot be read.
    expect(excluded).toEqual({ noEvidence: 4, unknownEvidence: 2, malformedEvidence: 1 });
  });

  it('gives every turn a date and an id that is unique in its conversation', async () => {
    const { conversations } = await load();
    for (const conversation of conversations) {
      expect(conversation.turns.every((turn) => turn.time !== null)).toBe(true);
      expect(new Set(conversation.turns.map((turn) => turn.id)).size).toBe(conversation.turns.length);
    }
  });

  it('only keeps questions whose evidence is in their conversation', async () => {
    const { conversations } = await load();
    for (const conversation of conversations) {
      const known = new Set(conversation.turns.map((turn) => turn.id));
      for (const question of conversation.questions) {
        expect(question.evidence.length).toBeGreaterThan(0);
        expect(question.evidence.every((id) => known.has(id))).toBe(true);
      }
    }
  });

  it('is a real retrieval problem: the newest turns almost never hold the answer, and word matching often does', async () => {
    const { conversations } = await load();
    const [conversation] = conversations;
    if (!conversation) throw new Error('no conversation');
    const share = async (method: typeof bm25) => {
      const find = await method.prepare(conversation);
      const answerable = conversation.questions.filter((question) => question.category !== 5);
      let found = 0;
      for (const question of answerable) {
        if (outcomeAt(await find(question), question.evidence, 10).all) found += 1;
      }
      return found / answerable.length;
    };
    expect(await share(recentWindow)).toBeLessThan(0.05);
    expect(await share(bm25)).toBeGreaterThan(0.3);
  });
});
