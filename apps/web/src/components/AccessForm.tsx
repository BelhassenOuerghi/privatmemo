import { type FormEvent, useState } from 'react';
import type { AccessAnswers, AccessResult } from '../lib/api';
import { useApp } from '../state';

// The same check the server makes: something, an @, and a domain with a dot. The address is not verified.
const EMAIL = /^[^\s@]+@[^\s@.]+(?:\.[^\s@.]+)+$/;

/** Whether the three answers are filled well enough to send. The button stays disabled until they are. */
export function readyToSend({ email, heardFrom, wantsToTest }: AccessAnswers): boolean {
  return EMAIL.test(email.trim()) && heardFrom.trim().length >= 2 && wantsToTest.trim().length >= 2;
}

export const PROBLEM: Record<Extract<AccessResult, { ok: false }>['reason'], string> = {
  invalid: 'One of the answers was not accepted. Please check the email address and try again.',
  limit: 'Too many forms were sent from this network today. Please try again tomorrow.',
  offline: 'The server could not be reached. Please try again in a moment.',
};

/**
 * The access form: three short answers for free model credits. It is not an account, and nothing in it
 * is needed to use the app: until it is sent, replies are scripted on this device and nothing is sent.
 */
export function AccessForm() {
  const { requestAccess, health } = useApp();
  const [answers, setAnswers] = useState<AccessAnswers>({ email: '', heardFrom: '', wantsToTest: '' });
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const perDay = health?.access?.messagesPerDay;
  const ready = readyToSend(answers) && !sending;

  const field = (key: keyof AccessAnswers) => ({
    value: answers[key],
    onChange: (event: { target: { value: string } }) =>
      setAnswers((current) => ({ ...current, [key]: event.target.value })),
  });

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!ready) return;
    setSending(true);
    setProblem(null);
    const result = await requestAccess({
      email: answers.email.trim(),
      heardFrom: answers.heardFrom.trim(),
      wantsToTest: answers.wantsToTest.trim(),
    });
    // On success this form is replaced by the message box, so only a refusal needs showing.
    setSending(false);
    if (!result.ok) setProblem(PROBLEM[result.reason]);
  };

  return (
    <form
      className="card access-card"
      aria-labelledby="access-title"
      onSubmit={(event) => void submit(event)}
    >
      <span className="eyebrow">Free credits</span>
      <h2 id="access-title">Get replies from a real language model</h2>
      <p className="muted">
        Until then, replies are scripted on this device and nothing is sent. Your memory works the same. Three
        short answers, with no account and no password.
      </p>
      <div className="form-grid access-fields">
        <label className="field">
          <span>Email</span>
          <input type="email" autoComplete="email" maxLength={254} {...field('email')} />
        </label>
        <label className="field">
          <span>How did you hear about PrivatMemo?</span>
          <input maxLength={200} placeholder="A post, a colleague, a CV…" {...field('heardFrom')} />
        </label>
        <label className="field">
          <span>What would you like to test?</span>
          <input maxLength={200} placeholder="Memory recall, the Inspector…" {...field('wantsToTest')} />
        </label>
      </div>
      <p className="access-fine">
        Your answers are stored in this project's database, in the EU, to see who tries PrivatMemo and why.
        Nobody will email you. They are deleted a year after the form, or at once from the Usage page.
      </p>
      {problem && (
        <p role="alert" className="access-problem">
          {problem}
        </p>
      )}
      <div className="access-send">
        <button type="submit" className="btn" disabled={!ready}>
          {sending ? 'Sending…' : 'Grab your free credits'}
        </button>
        {perDay !== undefined && perDay > 0 && <span className="muted">{perDay} model messages a day</span>}
      </div>
    </form>
  );
}
