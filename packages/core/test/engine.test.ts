import { describe, expect, it } from 'vitest';
import {
  buildExtractionMessages,
  buildPrompt,
  combineScore,
  cosine,
  createExport,
  createPersona,
  DEMO_NOTICE,
  demoReply,
  EXPORT_VERSION,
  greet,
  HASHING_CALIBRATION,
  HashingEmbedder,
  isFading,
  type Memory,
  markRecalled,
  parseExport,
  parseExtraction,
  recency,
  reconcile,
  retention,
  retrieve,
  STARTER_PERSONAS,
} from '../src/index';

const DAY = 86_400_000;
const NOW = Date.UTC(2026, 10, 29);

function memory(partial: Partial<Memory> & Pick<Memory, 'id' | 'text'>): Memory {
  return {
    type: 'fact',
    importance: 0.5,
    createdAt: NOW,
    recallCount: 0,
    status: 'active',
    companionId: 'mira',
    ...partial,
  };
}

describe('scoring', () => {
  it('cosine handles identical, orthogonal and degenerate vectors', () => {
    expect(cosine([1, 0], [1, 0])).toBeCloseTo(1);
    expect(cosine([1, 0], [0, 1])).toBeCloseTo(0);
    expect(cosine([], [])).toBe(0);
    expect(cosine([1, 2], [1, 2, 3])).toBe(0);
    expect(cosine([0, 0], [1, 1])).toBe(0);
  });

  it('recency halves every half-life and restarts on recall', () => {
    const old = memory({ id: 'a', text: 'x', createdAt: NOW - 30 * DAY });
    expect(recency(old, NOW)).toBeCloseTo(0.5);
    expect(recency({ ...old, lastRecalledAt: NOW }, NOW)).toBeCloseTo(1);
  });

  it('retention lasts longer for recalled and important memories', () => {
    const base = memory({ id: 'a', text: 'x', createdAt: NOW - 40 * DAY, importance: 0.2 });
    const recalled = { ...base, recallCount: 5 };
    const important = { ...base, importance: 0.9 };
    expect(retention(recalled, NOW)).toBeGreaterThan(retention(base, NOW));
    expect(retention(important, NOW)).toBeGreaterThan(retention(base, NOW));
    expect(isFading(base, NOW)).toBe(true);
    expect(isFading(recalled, NOW)).toBe(false);
    expect(isFading({ ...base, status: 'replaced' }, NOW)).toBe(false);
  });

  it('combineScore applies the weights', () => {
    expect(combineScore({ relevance: 1, recency: 1, importance: 1 })).toBeCloseTo(1);
    expect(
      combineScore(
        { relevance: 1, recency: 0, importance: 0 },
        { relevance: 0.6, recency: 0.2, importance: 0.2 },
      ),
    ).toBeCloseTo(0.6);
  });
});

describe('HashingEmbedder', () => {
  it('carries its own similarity cut-offs', () => {
    expect(new HashingEmbedder().calibration).toEqual({ minRelevance: 0.2, duplicate: 0.92, related: 0.2 });
  });

  const embedder = new HashingEmbedder();

  it('returns unit-length vectors of the stated size', async () => {
    const [vector] = await embedder.embed(['Wants to move into machine learning']);
    expect(vector).toHaveLength(embedder.dim);
    expect(Math.hypot(...(vector ?? []))).toBeCloseTo(1);
  });

  it('places texts that share words closer than unrelated texts', () => {
    const query = embedder.embedOne('Any tips for my machine learning interviews?');
    const related = embedder.embedOne('Wants to move into machine learning within a year');
    const unrelated = embedder.embedOne('Is allergic to peanuts');
    expect(cosine(query, related)).toBeGreaterThan(cosine(query, unrelated));
  });

  it('gives a zero vector for text with no content words', () => {
    expect(embedder.embedOne('the of and').every((value) => value === 0)).toBe(true);
  });
});

describe('retrieve', () => {
  const embedder = new HashingEmbedder();
  const withVector = (m: Memory): Memory => ({
    ...m,
    embedding: { model: embedder.id, vector: embedder.embedOne(m.text) },
  });
  const memories = [
    withVector(memory({ id: 'ml', text: 'Wants to move into machine learning', importance: 0.9 })),
    withVector(memory({ id: 'nut', text: 'Is allergic to peanuts', importance: 0.85 })),
    withVector(memory({ id: 'old', text: 'Lives in Lisbon', status: 'replaced' })),
    memory({ id: 'bare', text: 'Has no embedding yet' }),
  ];

  it('returns relevant active memories, best first, with their score parts', () => {
    const query = embedder.embedOne('How do I prepare for machine learning roles?');
    const out = retrieve(query, memories, {
      now: NOW,
      model: embedder.id,
      minRelevance: embedder.calibration.minRelevance,
    });
    expect(out.map((s) => s.memory.id)).toEqual(['ml']);
    const top = out[0];
    expect(top?.score).toBeCloseTo(
      combineScore({ relevance: top?.relevance ?? 0, recency: top?.recency ?? 0, importance: 0.9 }),
    );
  });

  it('never returns replaced memories or memories from another embedder', () => {
    const query = embedder.embedOne('Where do I live? Lisbon?');
    expect(retrieve(query, memories, { now: NOW, minRelevance: 0 }).map((s) => s.memory.id)).not.toContain(
      'old',
    );
    expect(retrieve(query, memories, { now: NOW, model: 'another-model', minRelevance: 0 })).toEqual([]);
  });

  it('respects k', () => {
    const query = embedder.embedOne('machine learning peanuts');
    expect(retrieve(query, memories, { now: NOW, k: 1, minRelevance: 0 })).toHaveLength(1);
  });

  it('markRecalled updates recall statistics without mutating the input', () => {
    const original = memories[0] as Memory;
    const [updated] = markRecalled([original], NOW + 5);
    expect(updated?.recallCount).toBe(1);
    expect(updated?.lastRecalledAt).toBe(NOW + 5);
    expect(original.recallCount).toBe(0);
  });
});

describe('reconcile', () => {
  let counter = 0;
  const context = () => ({
    now: NOW,
    companionId: 'mira',
    messageId: 'msg-1',
    newId: () => `new-${++counter}`,
    duplicateThreshold: HASHING_CALIBRATION.duplicate,
  });

  it('adds new memories', () => {
    const result = reconcile([], [{ text: 'Is vegetarian', type: 'fact', importance: 0.7 }], context());
    expect(result.added).toHaveLength(1);
    expect(result.added[0]).toMatchObject({
      text: 'Is vegetarian',
      status: 'active',
      recallCount: 0,
      companionId: 'mira',
      messageId: 'msg-1',
    });
    expect(result.memories).toHaveLength(1);
  });

  it('replaces a memory that fills the same attribute, and keeps the old one for the record', () => {
    const lisbon = memory({ id: 'lisbon', text: 'Lives in Lisbon', attribute: 'location' });
    const result = reconcile(
      [lisbon],
      [{ text: 'Lives in Berlin', type: 'fact', importance: 0.66, attribute: 'location' }],
      context(),
    );
    expect(result.replaced).toHaveLength(1);
    const old = result.memories.find((m) => m.id === 'lisbon');
    const fresh = result.added[0];
    expect(old?.status).toBe('replaced');
    expect(old?.replacedBy).toBe(fresh?.id);
    expect(fresh?.status).toBe('active');
    // The caller's list is untouched.
    expect(lisbon.status).toBe('active');
  });

  it('honours an explicit replacement chosen by the LLM extractor', () => {
    const goal = memory({ id: 'g1', text: 'Wants a data role', type: 'goal' });
    const result = reconcile(
      [goal],
      [{ text: 'Wants a machine learning role', type: 'goal', importance: 0.8, replaces: 'g1' }],
      context(),
    );
    expect(result.memories.find((m) => m.id === 'g1')?.status).toBe('replaced');
  });

  it('reinforces instead of duplicating when the same thing is said again', () => {
    const veg = memory({ id: 'veg', text: 'Is vegetarian', importance: 0.7 });
    const result = reconcile([veg], [{ text: 'is vegetarian.', type: 'fact', importance: 0.7 }], context());
    expect(result.added).toHaveLength(0);
    expect(result.reinforced.map((m) => m.id)).toEqual(['veg']);
    expect(result.memories).toHaveLength(1);
    expect(result.memories[0]?.importance).toBeCloseTo(0.75);
    expect(result.memories[0]?.lastRecalledAt).toBe(NOW);
  });

  it('treats near-identical embeddings as the same memory', () => {
    const vector = [1, 0, 0];
    const known = memory({ id: 'k', text: 'Enjoys hiking', embedding: { model: 'm', vector } });
    const result = reconcile(
      [known],
      [{ text: 'Likes to hike', type: 'preference', importance: 0.5, embedding: { model: 'm', vector } }],
      context(),
    );
    expect(result.added).toHaveLength(0);
    expect(result.reinforced).toHaveLength(1);
  });
});

describe('buildPrompt', () => {
  const persona = STARTER_PERSONAS[0];
  if (!persona) throw new Error('missing starter persona');

  it('puts persona and memories in the system message and keeps only recent history', () => {
    const history = Array.from({ length: 12 }, (_, i) => ({
      role: i % 2 === 0 ? ('user' as const) : ('assistant' as const),
      content: `turn ${i}`,
    }));
    const { messages, breakdown } = buildPrompt({
      persona,
      userName: 'Alex',
      memories: [{ text: 'Is vegetarian', type: 'fact' }],
      history,
      userMessage: 'What should I cook?',
      maxHistory: 4,
    });
    expect(messages[0]?.role).toBe('system');
    expect(messages[0]?.content).toContain('You are Mira');
    expect(messages[0]?.content).toContain('- Is vegetarian (fact)');
    expect(messages).toHaveLength(1 + 4 + 1);
    expect(messages.at(-1)).toEqual({ role: 'user', content: 'What should I cook?' });
    expect(breakdown.memoryCount).toBe(1);
    expect(breakdown.historyCount).toBe(4);
    expect(breakdown.totalTokens).toBe(
      breakdown.personaTokens + breakdown.memoryTokens + breakdown.historyTokens + breakdown.messageTokens,
    );
  });

  it('tells the model plainly when it knows nothing', () => {
    const { messages } = buildPrompt({ persona, userName: '', memories: [], history: [], userMessage: 'Hi' });
    expect(messages[0]?.content).toContain('You do not remember anything about the user yet');
  });
});

describe('LLM extraction', () => {
  it('lists known memories with their ids', () => {
    const [system, user] = buildExtractionMessages('I moved to Berlin', [
      { id: 'm1', text: 'Lives in Lisbon' },
    ]);
    expect(system?.content).toContain('[m1] Lives in Lisbon');
    // Stored statements are kept in English, which is the language recall by meaning can read.
    expect(system?.content).toContain('in English, whatever language the message is in');
    expect(user).toEqual({ role: 'user', content: 'I moved to Berlin' });
  });

  it('parses JSON wrapped in prose and code fences', () => {
    const raw =
      'Sure:\n```json\n{"memories":[{"text":"Lives in Berlin","type":"fact","importance":"0.7","attribute":"Location","replaces":"m1"}]}\n```';
    expect(parseExtraction(raw, new Set(['m1']))).toEqual([
      { text: 'Lives in Berlin', type: 'fact', importance: 0.7, attribute: 'location', replaces: 'm1' },
    ]);
  });

  it('drops invalid items, unknown ids and anything past the limit', () => {
    const raw = JSON.stringify({
      memories: [
        { text: 'Likes tea', type: 'preference', importance: 2, replaces: 'ghost' },
        { text: 'x', type: 'fact', importance: 0.5 },
        { text: 'Has an odd type', type: 'secret', importance: 0.5 },
        { text: 'Second valid', type: 'fact', importance: 0.4 },
        { text: 'Third valid', type: 'fact', importance: 0.4 },
        { text: 'Fourth valid', type: 'fact', importance: 0.4 },
        { text: 'Fifth valid', type: 'fact', importance: 0.4 },
      ],
    });
    const out = parseExtraction(raw, new Set());
    expect(out).toHaveLength(4);
    expect(out[0]).toEqual({ text: 'Likes tea', type: 'preference', importance: 1 });
  });

  it('returns nothing for output that is not JSON', () => {
    expect(parseExtraction('I could not find anything.', new Set())).toEqual([]);
    expect(parseExtraction('{"memories": "none"}', new Set())).toEqual([]);
    expect(parseExtraction('{broken', new Set())).toEqual([]);
  });
});

describe('export file', () => {
  const data = createExport({
    profileName: 'Alex',
    companions: STARTER_PERSONAS,
    memories: [memory({ id: 'a', text: 'Is vegetarian', embedding: { model: 'm', vector: [1, 2, 3] } })],
    messages: [{ id: 'm1', companionId: 'mira', role: 'user', text: 'Hi', createdAt: NOW }],
    now: new Date(NOW),
  });

  it('round-trips through JSON and leaves embeddings out', () => {
    const result = parseExport(JSON.stringify(data));
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    expect(result.data.version).toBe(EXPORT_VERSION);
    expect(result.data.memories[0]).not.toHaveProperty('embedding');
    expect(result.data.memories[0]?.text).toBe('Is vegetarian');
    expect(result.data.exportedAt).toBe('2026-11-29T00:00:00.000Z');
  });

  it('rejects timestamps that a date cannot hold', () => {
    const withStamp = (createdAt: number) => ({
      ...data,
      messages: [{ id: 'm1', companionId: 'mira', role: 'user', text: 'Hi', createdAt }],
    });
    expect(parseExport(withStamp(NOW)).ok).toBe(true);
    // A fraction, a negative value, and a value so large that adding one to it changes nothing.
    for (const createdAt of [NOW + 0.5, -1, 2 ** 53, Number.MAX_VALUE]) {
      expect(parseExport(withStamp(createdAt)).ok, String(createdAt)).toBe(false);
    }
  });

  it('rejects other files with a reason a person can act on', () => {
    expect(parseExport('not json')).toEqual({ ok: false, error: 'This file is not valid JSON.' });
    expect(parseExport({ hello: 'world' })).toEqual({
      ok: false,
      error: 'This is not a PrivatMemo export file.',
    });
    const future = parseExport({ ...data, version: 99 });
    expect(future.ok).toBe(false);
    if (!future.ok) expect(future.error).toContain('version 99');
  });

  it('rejects a damaged file and says where', () => {
    const damaged = { ...data, memories: [{ ...data.memories[0], importance: 7 }] };
    const result = parseExport(damaged);
    expect(result.ok).toBe(false);
    if (!result.ok) expect(result.error).toContain('memories.0.importance');
  });
});

describe('personas and scripted replies', () => {
  it('greets by name and falls back politely', () => {
    const mira = STARTER_PERSONAS[0];
    if (!mira) throw new Error('missing starter persona');
    expect(greet(mira, 'Alex')).toContain('Hello Alex');
    expect(greet(mira, '  ')).toContain('Hello there');
  });

  it('creates a custom persona with safe defaults', () => {
    const noor = createPersona({ id: 'c1', name: ' Noor ', role: '' });
    expect(noor).toMatchObject({ name: 'Noor', role: 'a helpful companion', starter: false });
  });

  it('describes what was kept and used, and always says it is scripted', () => {
    const reply = demoReply({
      userName: 'Alex',
      saved: ['Is a data analyst', 'Wants to move into machine learning'],
      used: ['Lives in Berlin'],
    });
    expect(reply).toContain(
      'Noted, Alex. I have kept 2 things: is a data analyst; and wants to move into machine learning.',
    );
    expect(reply).toContain('this looked relevant: lives in Berlin.');
    expect(reply.endsWith(DEMO_NOTICE)).toBe(true);
    expect(demoReply({ userName: '', saved: [], used: [] })).toContain('nothing in that message to remember');
  });
});
