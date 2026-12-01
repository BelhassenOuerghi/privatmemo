import { type ReactNode, useEffect } from 'react';
import { useApp } from '../state';
import { initialOf, Logo } from './Brand';

export interface NavEntry {
  path: string;
  label: string;
}

const TOUR: Record<number, { title: string; body: string; path: string }> = {
  1: {
    title: 'Tell your companion one thing about yourself',
    body: 'Write a sentence about your work, a goal or something coming up, then press Send.',
    path: '/app',
  },
  2: {
    title: 'See what it kept',
    body: 'The Memory Inspector on the right lists what was saved from your message. Later it also shows which memories each reply used.',
    path: '/app',
  },
  3: {
    title: 'Everything it knows is on one page',
    body: 'This is your Memory page. Read all of it, and remove anything with Forget.',
    path: '/app/memory',
  },
  4: {
    title: 'Take your memory with you',
    body: 'Download it as one file, import it on another device, and carry on where you stopped.',
    path: '/app/memory',
  },
};
const LAST_STEP = 4;

/** The frame around every signed-in page: navigation, companions, quota, and the guided tour. */
export function Shell({
  path,
  navigate,
  nav,
  children,
}: {
  path: string;
  navigate: (to: string) => void;
  nav: NavEntry[];
  children: ReactNode;
}) {
  const {
    data,
    busy,
    health,
    hasPass,
    selectCompanion,
    setTourStep,
    eraseEverything,
    startRecall,
    tab,
    takeOver,
  } = useApp();
  // The shell is only shown inside the app, so this is where the sentence model starts loading
  // and where this tab asks to be the one in use.
  useEffect(() => startRecall(), [startRecall]);
  // A tab that is loaded in the background does not take over from the one being used. It asks
  // when it is first looked at.
  useEffect(() => {
    if (tab !== 'idle') return;
    if (document.visibilityState !== 'hidden') {
      void takeOver();
      return;
    }
    const whenSeen = () => {
      if (document.visibilityState !== 'hidden') void takeOver();
    };
    document.addEventListener('visibilitychange', whenSeen);
    return () => document.removeEventListener('visibilitychange', whenSeen);
  }, [tab, takeOver]);
  const profile = data?.profile;
  if (!data || !profile) return null;

  const step = profile.tourStep;
  const tour = TOUR[step];
  // What limits this visitor is the pass: its messages today, of how many a day.
  const perDay = health?.access?.messagesPerDay;
  const left = health?.access?.pass?.valid ? health.access.pass.remaining : undefined;

  const goToStep = (next: number) => {
    void setTourStep(next);
    const target = TOUR[next];
    if (target) navigate(target.path);
  };

  const erase = () => {
    if (
      window.confirm(
        'This deletes your profile, conversations and memories from this browser, and your answers to the access form from the server. It cannot be undone.',
      )
    ) {
      void eraseEverything().then((erased) => {
        if (erased) navigate('/');
      });
    }
  };

  return (
    <div className="shell">
      <nav className="sidebar on-night" aria-label="Main">
        <div className="wordmark">
          <Logo />
          <span>
            PrivatMemo
            <small>Signed in on this device as {profile.name}</small>
          </span>
        </div>

        <div>
          {nav.map((entry) => (
            <a
              key={entry.path}
              href={entry.path}
              className="nav-item"
              aria-current={path === entry.path ? 'page' : undefined}
              onClick={(event) => {
                event.preventDefault();
                navigate(entry.path);
              }}
            >
              {entry.label}
            </a>
          ))}
        </div>

        <div>
          <div className="label" style={{ padding: '0 12px 8px', color: '#A3AEC2' }}>
            Companions
          </div>
          {data.companions.map((companion) => (
            <button
              key={companion.id}
              type="button"
              className="nav-item"
              aria-pressed={companion.id === profile.activeCompanionId}
              disabled={busy}
              onClick={() => {
                void selectCompanion(companion.id);
                navigate('/app');
              }}
            >
              <span className="avatar">{initialOf(companion.name)}</span>
              <span>
                <span style={{ color: '#fff' }}>{companion.name}</span>
                <small>{companion.role.replace(/^an? /, '')}</small>
              </span>
            </button>
          ))}
        </div>

        <div className="sidebar-card">
          Model messages left today
          {!hasPass ? (
            <strong style={{ marginTop: 8 }}>No free credits yet</strong>
          ) : left !== undefined && perDay ? (
            <>
              <div className="meter">
                <span style={{ width: `${Math.round((left / perDay) * 100)}%` }} />
              </div>
              <strong>
                {left} of {perDay}
              </strong>
            </>
          ) : (
            <strong style={{ marginTop: 8 }}>unknown</strong>
          )}
          <div style={{ marginTop: 8 }}>Your memories stay in this browser.</div>
        </div>

        <button type="button" className="nav-item" disabled={busy} onClick={erase}>
          Erase everything on this device
        </button>
      </nav>

      <main className="main">
        {tour && (
          <div className="tour on-night" role="status">
            <span className="step-chip">
              {step} of {LAST_STEP}
            </span>
            <div>
              <h2>{tour.title}</h2>
              <p>{tour.body}</p>
            </div>
            <div className="toolbar">
              {step > 2 && (
                <button type="button" className="btn btn-outline-night" onClick={() => goToStep(step - 1)}>
                  Back
                </button>
              )}
              {step >= 2 && (
                <button
                  type="button"
                  className="btn btn-light"
                  onClick={() => (step === LAST_STEP ? goToStep(0) : goToStep(step + 1))}
                >
                  {step === LAST_STEP ? 'Finish' : 'Next'}
                </button>
              )}
              <button
                type="button"
                className="btn btn-quiet"
                style={{ color: '#A3AEC2' }}
                onClick={() => void setTourStep(0)}
              >
                Skip tour
              </button>
            </div>
          </div>
        )}
        {children}
      </main>
    </div>
  );
}
