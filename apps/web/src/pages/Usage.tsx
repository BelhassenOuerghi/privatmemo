import { useState } from 'react';
import { useApp } from '../state';

/** What deleting the answers to the access form came to, as the page says it. */
export const DELETE_RESULT = {
  deleted:
    'Deleted. This browser has no free credits any more; fill the form in the chat again for model replies.',
  none: 'The server had nothing stored for this pass any more. This browser has no free credits now.',
  later:
    'The server could not be reached. This browser no longer uses the pass, and will ask the server to delete your answers the next time PrivatMemo opens here.',
} as const;

/** What the page says when this browser holds no pass. It cannot know about forms sent any other way. */
export const NO_PASS_HERE =
  "This browser holds no pass, so there is nothing here to delete. Answers sent from another browser, or before this browser's storage was cleared, are deleted a year after their form.";

/** What each state is called on the page. None of them says that a provider works: the server does not try them. */
export const STATE_LABEL = {
  ready: 'Configured',
  'no-model': 'No model id set',
  off: 'Not configured',
} as const;

/** Where replies ran and how much of today's free budget is left. Every number here is measured, none is a target. */
export function Usage() {
  const { data, health, hasPass, deleteAccess } = useApp();
  const [deleted, setDeleted] = useState<keyof typeof DELETE_RESULT | null>(null);
  const [deleting, setDeleting] = useState(false);
  const companionNames = new Map((data?.companions ?? []).map((persona) => [persona.id, persona.name]));
  const replies = (data?.messages ?? [])
    .filter((message) => message.role === 'assistant' && message.inspection)
    .slice(-20)
    .reverse();

  const startOfDay = new Date();
  startOfDay.setUTCHours(0, 0, 0, 0);
  const today = (data?.messages ?? []).filter(
    (message) =>
      message.role === 'assistant' && message.inspection && message.createdAt >= startOfDay.getTime(),
  );
  const tokensToday = today.reduce(
    (sum, message) =>
      sum + (message.inspection?.trace.promptTokens ?? 0) + (message.inspection?.trace.completionTokens ?? 0),
    0,
  );
  const modelReplies = today.filter((message) => message.inspection?.trace.provider !== 'scripted').length;
  const quota = health?.quota;
  const usedShare = quota ? 1 - quota.remaining / quota.perVisitorPerDay : 0;
  const perDay = health?.access?.messagesPerDay;
  const passLeft = hasPass ? health?.access?.pass : undefined;

  const removeAnswers = async () => {
    if (!window.confirm('Delete your answers to the access form? This browser loses its free credits.'))
      return;
    setDeleting(true);
    setDeleted(await deleteAccess());
    setDeleting(false);
  };

  return (
    <section className="page">
      <div className="page-head">
        <div>
          <h1>Usage</h1>
          <p>The free budget, and where each reply ran.</p>
        </div>
      </div>

      <div className="stat-grid" style={{ marginTop: 22 }}>
        <div className="card stat">
          <span className="muted">Model messages left today</span>
          <strong>{passLeft?.valid ? passLeft.remaining : hasPass ? 'unknown' : 'none'}</strong>
          <small>
            {!hasPass
              ? `This browser has no free credits yet. The form in the chat gives ${perDay ?? 'some'} a day.`
              : passLeft?.valid
                ? `of ${perDay} a day for this browser. Resets at midnight UTC.`
                : 'The model service could not be reached.'}
          </small>
        </div>
        <div className="card stat">
          <span className="muted">Requests left today</span>
          <strong>{quota ? quota.remaining : 'unknown'}</strong>
          {quota && (
            <div className="meter" style={{ marginTop: 10 }}>
              <span style={{ width: `${Math.round(Math.min(1, Math.max(0, usedShare)) * 100)}%` }} />
            </div>
          )}
          <small>
            {quota
              ? `of ${quota.perVisitorPerDay} per network address, for replies and memory extraction. Resets at midnight UTC.`
              : 'The model service could not be reached.'}
          </small>
        </div>
        <div className="card stat">
          <span className="muted">Replies today</span>
          <strong>{today.length}</strong>
          <small>
            {modelReplies} written by a model, {today.length - modelReplies} scripted on this device.
          </small>
        </div>
        <div className="card stat">
          <span className="muted">Chat tokens today</span>
          <strong>{tokensToday.toLocaleString('en-US')}</strong>
          <small>
            Prompt and reply tokens for chat replies. Counts marked est. are this app's estimate, and
            memory-extraction requests are not included.
          </small>
        </div>
      </div>

      <div className="card" style={{ marginTop: 20 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600 }}>Where replies run</h2>
        <p className="muted" style={{ marginTop: 4, fontSize: 13 }}>
          Providers are tried in this order. If one is out of quota or down, the next takes over.
        </p>
        {!health && (
          <p className="note" style={{ marginTop: 14 }}>
            The model service could not be reached.
          </p>
        )}
        {health && (
          <div className="rows" style={{ marginTop: 14 }}>
            <div style={{ gridTemplateColumns: '1.2fr 2fr 1.4fr' }}>
              <span>Provider</span>
              <span>Model</span>
              <span>Status</span>
            </div>
            {health.providers.map((provider) => (
              <div key={provider.name} style={{ gridTemplateColumns: '1.2fr 2fr 1.4fr' }}>
                <span style={{ fontWeight: 500 }}>{provider.label}</span>
                <span className="mono">{provider.model ?? 'none'}</span>
                <span>{STATE_LABEL[provider.state]}</span>
              </div>
            ))}
          </div>
        )}
        {health && !health.modelAvailable && (
          <p className="note" style={{ marginTop: 14 }}>
            No provider is configured on this deployment, so replies are scripted on this device. The memory
            system still runs for real.
          </p>
        )}
      </div>

      <div className="card" style={{ marginTop: 20 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600 }}>Your answers to the access form</h2>
        {hasPass ? (
          <>
            <p className="muted" style={{ marginTop: 4, fontSize: 13 }}>
              Stored in this project's database, in the EU: your email address, how you heard of PrivatMemo,
              what you wanted to test, when you sent the form, and the last day this browser used its pass,
              with how many replies and memory extractions it was served that day. Nobody will email you. They
              are deleted a year after the form, or now (Cloudflare keeps a restore history of the database
              for 7 days):
            </p>
            <button
              type="button"
              className="btn btn-secondary"
              style={{ marginTop: 14 }}
              disabled={deleting}
              onClick={() => void removeAnswers()}
            >
              Delete my answers
            </button>
          </>
        ) : (
          <p className="muted" style={{ marginTop: 4, fontSize: 13 }}>
            {deleting ? 'Deleting your answers…' : deleted ? DELETE_RESULT[deleted] : NO_PASS_HERE}
          </p>
        )}
      </div>

      <div className="card" style={{ marginTop: 20 }}>
        <h2 style={{ fontSize: 17, fontWeight: 600 }}>Recent replies</h2>
        {replies.length === 0 && (
          <p className="note" style={{ marginTop: 14 }}>
            No replies yet. Each one will be listed here with where it ran.
          </p>
        )}
        {replies.length > 0 && (
          <div className="rows" style={{ marginTop: 14 }}>
            <div style={{ gridTemplateColumns: '1.4fr 1fr 1.2fr 0.8fr 2fr' }}>
              <span>When</span>
              <span>Companion</span>
              <span>Tokens in / out</span>
              <span>Time</span>
              <span>Ran on</span>
            </div>
            {replies.map((message) => {
              const trace = message.inspection?.trace;
              if (!trace) return null;
              return (
                <div key={message.id} style={{ gridTemplateColumns: '1.4fr 1fr 1.2fr 0.8fr 2fr' }}>
                  <span>{new Date(message.createdAt).toLocaleString()}</span>
                  <span>{companionNames.get(message.companionId) ?? 'Unknown'}</span>
                  <span className="mono">
                    {trace.promptTokens} / {trace.completionTokens}
                    {trace.tokensEstimated ? ' est.' : ''}
                  </span>
                  <span className="mono">{(trace.latencyMs / 1000).toFixed(2)} s</span>
                  <span>{trace.providerLabel}</span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}
