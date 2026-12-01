import { greet } from '@privatmemo/core';
import { type FormEvent, useEffect, useMemo, useRef, useState } from 'react';
import { AccessForm } from '../components/AccessForm';
import { initialOf } from '../components/Brand';
import { Inspector } from '../components/Inspector';
import { useApp } from '../state';
import type { StoredMessage } from '../storage/store';

function summary(message: StoredMessage): string {
  const inspection = message.inspection;
  if (!inspection) return '';
  const { trace } = inspection;
  const tokens =
    trace.provider === 'scripted'
      ? 'no model reply'
      : `${trace.promptTokens} / ${trace.completionTokens} tokens`;
  const cutOff = trace.truncated ? ' · reply cut off' : '';
  return `${tokens} · ${(trace.latencyMs / 1000).toFixed(2)} s · ${trace.providerLabel}${cutOff}`;
}

export function Chat({ onOpenMemory }: { onOpenMemory: () => void }) {
  const { data, pending, notice, dismissNotice, send, draft, setDraft, hasPass, health } = useApp();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const endRef = useRef<HTMLDivElement>(null);
  // Messages a day the form has just given, shown where the form was, with the focus moved there.
  const [granted, setGranted] = useState<number | null>(null);
  const grantedRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (granted !== null) grantedRef.current?.focus();
  }, [granted]);

  const profile = data?.profile ?? null;
  const companion = data?.companions.find((persona) => persona.id === profile?.activeCompanionId) ?? null;
  const messages = useMemo(
    () => (data?.messages ?? []).filter((message) => message.companionId === companion?.id),
    [data?.messages, companion?.id],
  );
  const replies = messages.filter((message) => message.role === 'assistant' && message.inspection);
  const selected = replies.find((message) => message.id === selectedId) ?? replies.at(-1) ?? null;
  const knownCount = (data?.memories ?? []).filter((memory) => memory.status === 'active').length;
  const tourStep = profile?.tourStep ?? 0;
  const isPendingHere = pending !== null && pending.companionId === companion?.id;

  // Follow the conversation as it grows, the way a chat window is expected to.
  const lastMessageId = messages.at(-1)?.id;
  const pendingLength = pending?.text.length ?? 0;
  useEffect(() => {
    if (lastMessageId || pendingLength) endRef.current?.scrollIntoView({ block: 'nearest' });
  }, [lastMessageId, pendingLength]);

  if (!profile || !companion) return null;

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const text = draft.trim();
    if (!text || pending) return;
    setDraft('');
    setSelectedId(null);
    void send(text);
  };

  return (
    <section>
      <header className="chat-head">
        <span className="avatar">{initialOf(companion.name)}</span>
        <div>
          <h1>{companion.name}</h1>
          <p>{companion.role.replace(/^an? /, '')} · Standard mode</p>
        </div>
        <button type="button" className="pill pill-accent" onClick={onOpenMemory}>
          {knownCount === 0
            ? 'Knows nothing about you yet'
            : `Remembers ${knownCount} ${knownCount === 1 ? 'thing' : 'things'} about you`}
        </button>
      </header>

      <div className="chat-body">
        <div className="chat-thread">
          {notice && (
            <div className="banner" role="status" style={{ marginBottom: 18 }}>
              <span style={{ flex: '1 1 auto' }}>{notice}</span>
              <button type="button" className="btn btn-quiet" onClick={dismissNotice}>
                Dismiss
              </button>
            </div>
          )}

          <div className="bubble-row">
            <div className="bubble">{greet(companion, profile.name)}</div>
          </div>

          {messages.map((message) =>
            message.role === 'user' ? (
              <div className="bubble-row from-user" key={message.id}>
                <div className="bubble">{message.text}</div>
              </div>
            ) : (
              <div className="bubble-row" key={message.id}>
                <div className={`bubble${selected?.id === message.id ? ' is-selected' : ''}`}>
                  {message.text}
                </div>
                {message.inspection && (
                  <div className="bubble-meta">
                    <button
                      type="button"
                      className="pill pill-accent"
                      aria-pressed={selected?.id === message.id}
                      onClick={() => setSelectedId(message.id)}
                    >
                      {message.inspection.used.length} used · {message.inspection.saved.length} saved
                    </button>
                    <span>{summary(message)}</span>
                  </div>
                )}
              </div>
            ),
          )}

          {isPendingHere && pending && (
            <>
              <div className="bubble-row from-user">
                <div className="bubble">{pending.userText}</div>
              </div>
              <div className="bubble-row">
                <div className="bubble">{pending.text || `${companion.name} is thinking…`}</div>
              </div>
            </>
          )}
          {/* Announces each finished reply to screen readers, including scripted ones that never stream. */}
          <div className="sr-only" aria-live="polite">
            {replies.at(-1)?.text ?? ''}
          </div>
          <div ref={endRef} />

          <form className={`composer${tourStep === 1 ? ' is-highlighted' : ''}`} onSubmit={submit}>
            <label className="sr-only" htmlFor="message">
              Message
            </label>
            <input
              id="message"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder={`Write to ${companion.name}…`}
              maxLength={2000}
              autoComplete="off"
            />
            <button type="submit" className="btn" disabled={pending !== null || draft.trim() === ''}>
              Send
            </button>
          </form>
          {tourStep === 1 && messages.length === 0 && (
            <button
              type="button"
              className="btn btn-quiet"
              style={{ marginTop: 8 }}
              onClick={() =>
                setDraft("I'm a data analyst and I want to move into machine learning within a year.")
              }
            >
              Not sure what to write? Use an example
            </button>
          )}
          <p className="composer-note">
            Standard mode: for every reply, the Inspector lists under "Sent to the model" what left this
            browser.
          </p>
          {!hasPass && <AccessForm onGranted={setGranted} />}
          {hasPass && granted !== null && (
            <div className="card access-card" role="status" tabIndex={-1} ref={grantedRef}>
              <strong>Done: this browser has {granted} model messages a day.</strong>{' '}
              {health?.modelAvailable === false
                ? 'No model is configured on this server at the moment, so replies stay scripted for now.'
                : 'Replies now come from a language model.'}
            </div>
          )}
        </div>

        <Inspector inspection={selected?.inspection ?? null} highlighted={tourStep === 2} />
      </div>
    </section>
  );
}
