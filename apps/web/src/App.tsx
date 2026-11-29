import { useEffect } from 'react';
import { type NavEntry, Shell } from './components/Shell';
import { About } from './pages/About';
import { Chat } from './pages/Chat';
import { Landing } from './pages/Landing';
import { MemoryPage } from './pages/Memory';
import { Onboarding } from './pages/Onboarding';
import { Usage } from './pages/Usage';
import { usePath } from './router';
import { useApp } from './state';

const NAV: NavEntry[] = [
  { path: '/app', label: 'Chat' },
  { path: '/app/memory', label: 'Memory' },
  { path: '/app/usage', label: 'Usage' },
  { path: '/app/about', label: 'How it works' },
];

export function App({ initialPath = '/' }: { initialPath?: string }) {
  const [path, navigate] = usePath(initialPath);
  const { data, start, storageFailed, retryStorage, tab, takeOver } = useApp();
  const hasProfile = Boolean(data?.profile);
  const loaded = data !== null;

  // Keep the address and the state consistent: no app pages without a profile, no onboarding with one.
  useEffect(() => {
    if (!loaded) return;
    if (!hasProfile && path.startsWith('/app')) navigate('/start', { replace: true });
    if (hasProfile && path === '/start') navigate('/app', { replace: true });
  }, [loaded, hasProfile, path, navigate]);

  if (path === '/') return <Landing onStart={() => navigate(hasProfile ? '/app' : '/start')} />;
  // Another tab is in use. Everything but the landing page could change stored data, so none of it is shown.
  if (tab === 'elsewhere') return <Paused onUseHere={() => void takeOver()} />;
  if (storageFailed) return <StorageProblem onRetry={retryStorage} onHome={() => navigate('/')} />;
  if (!loaded) return null;

  if (!hasProfile) {
    return (
      <Onboarding
        onStart={(name, companion) =>
          void start(name, companion).then(() => navigate('/app', { replace: true }))
        }
      />
    );
  }

  return (
    <Shell path={path} navigate={navigate} nav={NAV}>
      {path === '/app/memory' ? (
        <MemoryPage />
      ) : path === '/app/usage' ? (
        <Usage />
      ) : path === '/app/about' ? (
        <About />
      ) : (
        <Chat onOpenMemory={() => navigate('/app/memory')} />
      )}
    </Shell>
  );
}

/** Shown when the browser will not open its storage, instead of a blank page. */
function StorageProblem({ onRetry, onHome }: { onRetry: () => void; onHome: () => void }) {
  return (
    <main className="onboarding">
      <div className="onboarding-inner" style={{ maxWidth: 640 }}>
        <span className="step-chip">Storage unavailable</span>
        <h1>This browser would not open PrivatMemo's storage.</h1>
        <p className="muted" style={{ marginTop: 12, fontSize: 17 }}>
          PrivatMemo keeps everything in this browser, so it cannot start without that storage. This happens
          in some private-browsing modes, when site data is blocked, or when a newer version of the app has
          already been used here. Nothing has been lost, and nothing was sent anywhere.
        </p>
        <div className="toolbar" style={{ marginTop: 24 }}>
          <button type="button" className="btn" onClick={onRetry}>
            Try again
          </button>
          <button type="button" className="btn btn-secondary" onClick={onHome}>
            Back to the start page
          </button>
        </div>
      </div>
    </main>
  );
}

/** Shown instead of the app when another tab has taken over. */
function Paused({ onUseHere }: { onUseHere: () => void }) {
  return (
    <main className="onboarding">
      <div className="onboarding-inner" style={{ maxWidth: 640 }}>
        <span className="step-chip">Paused</span>
        <h1>PrivatMemo is open in another tab.</h1>
        <p className="muted" style={{ marginTop: 12, fontSize: 17 }}>
          Everything is stored in this browser, and two tabs writing at once would undo each other's work, so
          only one tab is in use at a time. What you do in the other tab is saved, and what you were typing
          here is kept. Use the button to carry on here; in most browsers this tab also carries on by itself
          when the other one is closed.
        </p>
        <div className="toolbar" style={{ marginTop: 24 }}>
          <button type="button" className="btn" onClick={onUseHere}>
            Use it here
          </button>
        </div>
      </div>
    </main>
  );
}
