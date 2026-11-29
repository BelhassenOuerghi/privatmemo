import { describe, expect, it } from 'vitest';
import { type ChatEvent, decodeEvent, encodeEvent, readProviderChunk, sseData } from '../src/index';

// Present in every runtime the tests run on; declared so the package compiles without DOM or Node types.
declare const TextEncoder: new () => { encode(text: string): Uint8Array };

/** A byte stream that hands out the given chunks one read at a time. */
function streamOf(chunks: string[]) {
  const encoder = new TextEncoder();
  let index = 0;
  let released = false;
  return {
    get released() {
      return released;
    },
    getReader() {
      return {
        async read() {
          if (index >= chunks.length) return { done: true };
          const value = encoder.encode(chunks[index++] ?? '');
          return { done: false, value };
        },
        releaseLock() {
          released = true;
        },
      };
    },
  };
}

async function collect(chunks: string[]): Promise<string[]> {
  const out: string[] = [];
  for await (const payload of sseData(streamOf(chunks))) out.push(payload);
  return out;
}

describe('sseData', () => {
  it('yields each data line and ignores comments and other fields', async () => {
    expect(await collect(['data: one\n\n: keep-alive\nevent: x\ndata: two\n\n'])).toEqual(['one', 'two']);
  });

  it('joins a payload that arrives split across reads', async () => {
    expect(await collect(['data: {"a"', ':1}\n', '\ndata: [DO', 'NE]\n\n'])).toEqual(['{"a":1}', '[DONE]']);
  });

  it('handles CRLF line endings and a final line without a newline', async () => {
    expect(await collect(['data: one\r\n\r\ndata: last'])).toEqual(['one', 'last']);
  });

  it('does not split a multi-byte character across reads', async () => {
    const bytes = new TextEncoder().encode('data: ラーメン\n');
    const first = bytes.slice(0, 8);
    const second = bytes.slice(8);
    let step = 0;
    const stream = {
      getReader: () => ({
        async read() {
          step += 1;
          if (step === 1) return { done: false, value: first };
          if (step === 2) return { done: false, value: second };
          return { done: true };
        },
        releaseLock() {},
      }),
    };
    const out: string[] = [];
    for await (const payload of sseData(stream)) out.push(payload);
    expect(out).toEqual(['ラーメン']);
  });

  it('releases the reader when the consumer stops early', async () => {
    const stream = streamOf(['data: one\n', 'data: two\n']);
    for await (const _payload of sseData(stream)) break;
    expect(stream.released).toBe(true);
  });
});

describe('chat events', () => {
  it('round-trips through encode and decode', () => {
    const events: ChatEvent[] = [
      { type: 'meta', provider: 'groq', providerLabel: 'Groq', model: 'some-model' },
      { type: 'delta', text: 'Hello\n"quoted"' },
      { type: 'done', usage: { promptTokens: 10, completionTokens: 4 } },
      { type: 'error', message: 'stopped' },
    ];
    for (const event of events) {
      const wire = encodeEvent(event);
      expect(wire.startsWith('data: ')).toBe(true);
      expect(wire.endsWith('\n\n')).toBe(true);
      expect(decodeEvent(wire.slice(6).trim())).toEqual(event);
    }
  });

  it('returns null for payloads that are not events', () => {
    expect(decodeEvent('not json')).toBeNull();
    expect(decodeEvent('42')).toBeNull();
    expect(decodeEvent('{"no":"type"}')).toBeNull();
  });
});

describe('readProviderChunk', () => {
  it('reads the model a provider says is answering', () => {
    expect(readProviderChunk('{"model":"some/model:free","choices":[{"delta":{"content":"Hi"}}]}')).toEqual({
      finished: false,
      text: 'Hi',
      model: 'some/model:free',
    });
    // Anything that is not a non-empty string is left out.
    expect(readProviderChunk('{"model":42,"choices":[]}')).toEqual({ finished: false });
    expect(readProviderChunk('{"model":"","choices":[]}')).toEqual({ finished: false });
  });

  it('reads text deltas', () => {
    expect(readProviderChunk('{"choices":[{"delta":{"content":"Hi"}}]}')).toEqual({
      finished: false,
      text: 'Hi',
    });
  });

  it('reads usage from the final chunk', () => {
    expect(
      readProviderChunk(
        '{"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":5,"total_tokens":17}}',
      ),
    ).toEqual({ finished: false, usage: { promptTokens: 12, completionTokens: 5 } });
  });

  it('recognises the end marker', () => {
    expect(readProviderChunk('[DONE]')).toEqual({ finished: true });
  });

  it('skips role-only chunks, empty deltas and malformed lines', () => {
    expect(readProviderChunk('{"choices":[{"delta":{"role":"assistant"}}]}')).toEqual({ finished: false });
    expect(readProviderChunk('{"choices":[{"delta":{"content":""}}]}')).toEqual({ finished: false });
    expect(readProviderChunk('{oops')).toEqual({ finished: false });
  });
});
