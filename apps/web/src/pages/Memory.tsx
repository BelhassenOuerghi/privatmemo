import { isFading, MEMORY_TYPES, type Memory, type MemoryType, parseExport } from '@privatmemo/core';
import { type ChangeEvent, useMemo, useRef, useState } from 'react';
import { useApp } from '../state';

type Filter = 'all' | MemoryType;

const FILTERS: { id: Filter; label: string }[] = [
  { id: 'all', label: 'All' },
  ...MEMORY_TYPES.map((type) => ({ id: type, label: `${type.charAt(0).toUpperCase()}${type.slice(1)}s` })),
];

const DAY_MS = 86_400_000;

function learned(memory: Memory, now: number, companionName: string | undefined): string {
  const days = Math.floor((now - memory.createdAt) / DAY_MS);
  const when = days <= 0 ? 'today' : days === 1 ? 'yesterday' : `${days} days ago`;
  const recalls =
    memory.recallCount === 0
      ? 'not recalled yet'
      : `recalled ${memory.recallCount} time${memory.recallCount === 1 ? '' : 's'}`;
  return `Learned ${when}${companionName ? ` with ${companionName}` : ''} · ${recalls}`;
}

/** Saves text as a file on the visitor's device. Nothing is uploaded. */
function download(filename: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}

export function MemoryPage() {
  const { data, busy, lastForgotten, forget, undoForget, exportData, importData, eraseEverything } = useApp();
  const [filter, setFilter] = useState<Filter>('all');
  const [message, setMessage] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const now = Date.now();

  const memories = data?.memories ?? [];
  const companionNames = useMemo(
    () => new Map((data?.companions ?? []).map((persona) => [persona.id, persona.name])),
    [data?.companions],
  );
  const textById = useMemo(() => new Map(memories.map((memory) => [memory.id, memory.text])), [memories]);
  const shown = useMemo(
    () =>
      memories
        .filter((memory) => filter === 'all' || memory.type === filter)
        // Active memories first, most important first; replaced ones at the end.
        .sort(
          (a, b) =>
            Number(a.status === 'replaced') - Number(b.status === 'replaced') || b.importance - a.importance,
        ),
    [memories, filter],
  );
  const tourStep = data?.profile?.tourStep ?? 0;

  const onExport = () => {
    const file = exportData();
    if (!file) return;
    download(`privatmemo-${file.exportedAt.slice(0, 10)}.json`, JSON.stringify(file, null, 2));
    setMessage(
      `Saved ${file.memories.length} memories and ${file.messages.length} messages to a file on this device.`,
    );
  };

  const onImport = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    const parsed = parseExport(await file.text());
    if (!parsed.ok) {
      setMessage(parsed.error);
      return;
    }
    // Importing replaces the profile and its conversations too, so it always asks, memories or not.
    const confirmed = window.confirm(
      'Importing replaces everything stored in this browser with the contents of the file. Continue?',
    );
    if (!confirmed) return;
    await importData(parsed.data);
    setMessage(
      `Imported ${parsed.data.memories.length} memories and ${parsed.data.messages.length} messages.`,
    );
  };

  return (
    <section className="page">
      <div className="page-head">
        <div>
          <h1>Memory</h1>
          <p>Everything your companions know about you. You can remove any of it.</p>
        </div>
        <div className={`toolbar${tourStep === 4 ? ' is-highlighted' : ''}`} style={{ padding: 6 }}>
          <button type="button" className="btn" onClick={onExport}>
            Download my memory
          </button>
          <button
            type="button"
            className="btn btn-secondary"
            disabled={busy}
            onClick={() => fileInput.current?.click()}
          >
            Import a file
          </button>
          <input
            ref={fileInput}
            type="file"
            tabIndex={-1}
            accept="application/json,.json"
            className="sr-only"
            aria-label="Import a PrivatMemo export file"
            onChange={onImport}
          />
        </div>
      </div>

      {message && (
        <p className="note" role="status" style={{ marginTop: 14 }}>
          {message}
        </p>
      )}

      <div className={tourStep === 3 ? 'is-highlighted' : undefined} style={{ marginTop: 22, padding: 6 }}>
        <div className="toolbar">
          {FILTERS.map((item) => (
            <button
              key={item.id}
              type="button"
              className="pill"
              aria-pressed={filter === item.id}
              onClick={() => setFilter(item.id)}
            >
              {item.label}
            </button>
          ))}
        </div>

        <div
          className="toolbar muted"
          style={{ margin: '14px 0 12px', justifyContent: 'space-between', fontSize: 13 }}
        >
          <span>
            {shown.length} {shown.length === 1 ? 'memory' : 'memories'} shown
          </span>
          {lastForgotten && (
            <button type="button" className="pill pill-accent" onClick={() => void undoForget()}>
              Undo: restore "{lastForgotten.text}"
            </button>
          )}
        </div>

        {shown.length === 0 && (
          <p className="note">
            {memories.length === 0
              ? 'Nothing here yet. Send a message in Chat, and what matters will be listed here.'
              : 'No memories of this kind.'}
          </p>
        )}

        {shown.map((memory) => {
          const replaced = memory.status === 'replaced';
          const fading = isFading(memory, now);
          return (
            <div
              key={memory.id}
              className={`memory-row${replaced ? ' is-inactive is-replaced' : ''}${fading ? ' is-inactive' : ''}`}
            >
              <div>
                <div className="memory-text">{memory.text}</div>
                <div className="memory-meta">
                  <span className="tag">{memory.type}</span>{' '}
                  {learned(memory, now, companionNames.get(memory.companionId))}
                </div>
                {replaced && (
                  <div className="memory-note">
                    {memory.replacedBy && textById.has(memory.replacedBy)
                      ? `Replaced by "${textById.get(memory.replacedBy)}"`
                      : 'Replaced'}
                  </div>
                )}
                {fading && <div className="memory-note">Fading: not recalled for a while</div>}
              </div>
              <div>
                <div className="toolbar" style={{ justifyContent: 'space-between' }}>
                  <span>Importance</span>
                  <span className="mono" style={{ color: 'var(--ink)' }}>
                    {memory.importance.toFixed(2)}
                  </span>
                </div>
                <div className="meter" style={{ marginTop: 6 }}>
                  <span style={{ width: `${Math.round(memory.importance * 100)}%` }} />
                </div>
              </div>
              <button
                type="button"
                className="btn btn-secondary"
                disabled={busy}
                onClick={() => void forget(memory.id)}
                aria-label={`Forget: ${memory.text}`}
              >
                Forget
              </button>
            </div>
          );
        })}
      </div>
      <div className="card" style={{ marginTop: 24 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600 }}>Erase everything</h2>
        <p className="muted" style={{ marginTop: 4, fontSize: 13 }}>
          Deletes your profile, conversations and memories from this browser, and your answers to the access
          form from the server: at once, or the next time PrivatMemo opens here if the server cannot be
          reached. Download your memory first if you want to keep it.
        </p>
        <button
          type="button"
          className="btn btn-secondary"
          style={{ marginTop: 14 }}
          disabled={busy}
          onClick={() => {
            if (window.confirm('Delete everything stored in this browser? This cannot be undone.')) {
              void eraseEverything();
            }
          }}
        >
          Erase everything on this device
        </button>
      </div>
    </section>
  );
}
