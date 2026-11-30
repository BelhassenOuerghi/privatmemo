import { useApp } from '../state';

/** What each state is called on the page. None of them says that a provider works: the server does not try them. */
export const STATE_LABEL = {
  ready: 'Configured',
  'no-model': 'No model id set',
  off: 'Not configured',
} as const;

/** Where replies ran and how much of today's free budget is left. Every number here is measured, none is a target. */
export function Usage() {
  const { data, health } = useApp();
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
          <span className="muted">Requests left today</span>
          <strong>{quota ? quota.remaining : 'unknown'}</strong>
          {quota && (
            <div className="meter" style={{ marginTop: 10 }}>
              <span style={{ width: `${Math.round(Math.min(1, Math.max(0, usedShare)) * 100)}%` }} />
            </div>
          )}
          <small>
            {quota
              ? `of ${quota.perVisitorPerDay} per visitor. Resets at midnight UTC.`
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
