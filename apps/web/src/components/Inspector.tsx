import { describeEmbedder } from '../embedding/describe';
import type { Inspection } from '../storage/store';

const two = (value: number) => value.toFixed(2);
const percent = (value: number) => `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%`;

const EXTRACTION_LABEL: Record<Inspection['extraction'], string> = {
  model: 'Extracted by the language model.',
  rules: 'Extracted by the on-device rules.',
  skipped: 'The on-device check judged this message not worth remembering.',
  pending: 'Memory extraction was interrupted before it finished, so nothing was saved from this message.',
};

const CHANGE_LABEL = {
  new: 'New memory',
  replaced: 'Replaces',
  reinforced: 'Already known, reinforced',
} as const;

function Score({ label, value }: { label: string; value: number }) {
  return (
    <>
      <span>{label}</span>
      <div className="meter">
        <span style={{ width: percent(value) }} />
      </div>
      <span className="mono">{two(value)}</span>
    </>
  );
}

/** Explains one reply: what was saved from the message, what was recalled, what was sent, and where it ran. */
export function Inspector({
  inspection,
  highlighted,
}: {
  inspection: Inspection | null;
  highlighted?: boolean;
}) {
  return (
    <aside className={`inspector card${highlighted ? ' is-highlighted' : ''}`} aria-label="Memory Inspector">
      <h2>Memory Inspector</h2>
      <p className="muted" style={{ marginTop: 2, fontSize: 13 }}>
        Why the selected reply said what it said.
      </p>

      {!inspection && (
        <p className="note" style={{ marginTop: 18 }}>
          Nothing to inspect yet. Send a message, and this panel shows what was saved from it and which
          memories the reply used.
        </p>
      )}

      {inspection && (
        <>
          <h3>Saved from this turn</h3>
          {inspection.saved.length === 0 && (
            <p className="note">Nothing. {EXTRACTION_LABEL[inspection.extraction]}</p>
          )}
          {inspection.saved.map((item) => (
            <div className="insp-item is-saved" key={item.memoryId}>
              <strong>{item.text}</strong>
              <small>
                <span className="tag">{item.type}</span>{' '}
                {item.change === 'replaced'
                  ? `Replaces "${item.replacedText ?? ''}"`
                  : CHANGE_LABEL[item.change]}
              </small>
            </div>
          ))}
          {inspection.saved.length > 0 && (
            <p className="muted" style={{ fontSize: 12 }}>
              {EXTRACTION_LABEL[inspection.extraction]}
            </p>
          )}

          <h3>Memories used</h3>
          {inspection.used.length === 0 && (
            <p className="note">None. Nothing relevant was known for this message.</p>
          )}
          {inspection.used.map((item) => (
            <div className="insp-item" key={item.memoryId}>
              <strong>{item.text}</strong>
              <small>
                <span className="tag">{item.type}</span>
              </small>
              <div className="scores">
                <Score label="Relevance" value={item.relevance} />
                <Score label="Recency" value={item.recency} />
                <Score label="Importance" value={item.importance} />
              </div>
              <small>
                Combined score <span className="mono">{two(item.score)}</span>
              </small>
            </div>
          ))}

          <h3>Sent to the model</h3>
          {inspection.delivery === 'not-sent' && (
            <p className="note">
              Nothing was sent: the server could not be reached, so the reply was scripted on this device.
            </p>
          )}
          {inspection.delivery === 'no-pass' && (
            <p className="note">
              Nothing was sent: replies come from a model once this browser has free credits from the form
              below the message box. This reply was scripted on this device.
            </p>
          )}
          {inspection.sent && (
            <div>
              <div className="sent-row">
                <span>Companion description, with your first name</span>
                <span className="mono muted">{inspection.sent.personaTokens} tokens</span>
              </div>
              <div className="sent-row">
                <span>
                  {inspection.sent.memoryCount} {inspection.sent.memoryCount === 1 ? 'memory' : 'memories'}
                </span>
                <span className="mono muted">{inspection.sent.memoryTokens} tokens</span>
              </div>
              <div className="sent-row">
                <span>
                  {inspection.sent.historyCount} earlier{' '}
                  {inspection.sent.historyCount === 1 ? 'message' : 'messages'}
                </span>
                <span className="mono muted">{inspection.sent.historyTokens} tokens</span>
              </div>
              <div className="sent-row">
                <span>Your message</span>
                <span className="mono muted">{inspection.sent.messageTokens} tokens</span>
              </div>
            </div>
          )}
          {inspection.extractionRequest && (
            <ExtractionRequest
              // Records written by an earlier build have no list of memories.
              known={inspection.extractionRequest.known ?? []}
              tokens={inspection.extractionRequest.tokens}
            />
          )}
          {inspection.delivery === 'no-reply' && (
            <p className="note" style={{ marginTop: 10 }}>
              This was sent to the PrivatMemo server, which may have passed it on to a model provider, but no
              model answered, so the reply was scripted on this device.
            </p>
          )}

          <h3>Trace</h3>
          <div className="trace-grid">
            <div>
              <small>Ran on</small>
              {inspection.trace.providerLabel}
            </div>
            <div>
              <small>Model</small>
              <span className="mono">{inspection.trace.model ?? 'none'}</span>
            </div>
            <div>
              <small>Reply time</small>
              <span className="mono">{(inspection.trace.latencyMs / 1000).toFixed(2)} s</span>
            </div>
            <div>
              <small>Tokens in / out{inspection.trace.tokensEstimated ? ' (estimated)' : ''}</small>
              <span className="mono">
                {inspection.trace.promptTokens} / {inspection.trace.completionTokens}
              </span>
            </div>
          </div>
          <p className="muted" style={{ marginTop: 10, fontSize: 12 }}>
            {`Memories were found ${describeEmbedder(inspection.embedder)} (`}
            <span className="mono">{inspection.embedder}</span>).
          </p>
        </>
      )}
    </aside>
  );
}

/** The second request of a turn: the message again, and every stored memory that went with it, by name. */
function ExtractionRequest({
  known,
  tokens,
}: {
  known: { memoryId: string; text: string }[];
  tokens: number;
}) {
  return (
    <div>
      <div className="sent-row">
        <span>
          {known.length === 0
            ? 'Your message again, to extract memories'
            : 'Your message again, with the memories below, to extract memories'}
        </span>
        <span className="mono muted">{tokens} tokens</span>
      </div>
      {known.length > 0 && (
        <div className="sent-known">
          <span className="muted">Sent with it, so the model can tell what your message replaces:</span>
          <ul>
            {known.map((memory) => (
              <li key={memory.memoryId}>{memory.text}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
