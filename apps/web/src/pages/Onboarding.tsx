import { createPersona, type Persona, STARTER_PERSONAS } from '@privatmemo/core';
import { type FormEvent, useState } from 'react';
import { initialOf } from '../components/Brand';

const BLURBS: Record<string, string> = {
  mira: 'Plans with you, keeps track of your goals and holds you to them.',
  kenji: 'Remembers your level and your mistakes, and practises what you need.',
  ada: 'Runs practice interviews and remembers what you keep getting wrong.',
};

const CUSTOM = 'custom';

/** First run: a first name and a first companion. No account, nothing sent anywhere. */
export function Onboarding({ onStart }: { onStart: (name: string, companion: Persona) => void }) {
  const [name, setName] = useState('');
  const [choice, setChoice] = useState<string>(STARTER_PERSONAS[0]?.id ?? CUSTOM);
  const [customName, setCustomName] = useState('');
  const [customRole, setCustomRole] = useState('');

  const starter = STARTER_PERSONAS.find((persona) => persona.id === choice);
  const chosenName = starter?.name ?? (customName.trim() || 'your companion');
  const ready = name.trim() !== '' && (starter !== undefined || customName.trim() !== '');

  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (!ready) return;
    const companion =
      starter ?? createPersona({ id: `custom-${crypto.randomUUID()}`, name: customName, role: customRole });
    onStart(name.trim(), companion);
  };

  return (
    <main className="onboarding">
      <form className="onboarding-inner" onSubmit={submit}>
        <span className="step-chip">Getting started</span>
        <h1>What should your companions call you?</h1>
        <p className="muted" style={{ marginTop: 12, maxWidth: 640, fontSize: 17 }}>
          There is no account. Your name and everything you say are stored in this browser only.
        </p>

        <div className="form-grid" style={{ marginTop: 24, maxWidth: 420 }}>
          <label className="field">
            <span>First name</span>
            <input
              value={name}
              onChange={(event) => setName(event.target.value)}
              autoComplete="given-name"
              maxLength={40}
              required
            />
          </label>
        </div>

        <h2 style={{ marginTop: 40, fontSize: 24, fontWeight: 600 }}>Who would you like to talk to first?</h2>
        <p className="muted" style={{ marginTop: 8 }}>
          You can add more later. They all share one memory of you.
        </p>

        <div className="choice-grid">
          {STARTER_PERSONAS.map((persona) => (
            <button
              key={persona.id}
              type="button"
              className="choice"
              aria-pressed={choice === persona.id}
              onClick={() => setChoice(persona.id)}
            >
              <span className="avatar">{initialOf(persona.name)}</span>
              <strong>{persona.name}</strong>
              <em>{persona.role.replace(/^an? /, '')}</em>
              <span>{BLURBS[persona.id]}</span>
            </button>
          ))}
          <button
            type="button"
            className="choice"
            aria-pressed={choice === CUSTOM}
            onClick={() => setChoice(CUSTOM)}
          >
            <span className="avatar" style={{ background: '#131926', color: '#fff' }}>
              +
            </span>
            <strong>Create your own</strong>
            <em>Any name, any job</em>
            <span>It starts knowing nothing about you and learns as you talk.</span>
          </button>
        </div>

        {choice === CUSTOM && (
          <div className="card form-grid" style={{ marginTop: 20 }}>
            <label className="field">
              <span>Companion's name</span>
              <input
                value={customName}
                onChange={(event) => setCustomName(event.target.value)}
                maxLength={40}
              />
            </label>
            <label className="field">
              <span>What should they help you with?</span>
              <input
                value={customRole}
                onChange={(event) => setCustomRole(event.target.value)}
                placeholder="a study partner for statistics"
                maxLength={100}
              />
            </label>
          </div>
        )}

        <button type="submit" className="btn btn-lg" style={{ marginTop: 28 }} disabled={!ready}>
          Start talking to {chosenName}
        </button>
      </form>
    </main>
  );
}
