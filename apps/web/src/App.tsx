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
  const { data, start } = useApp();
  const hasProfile = Boolean(data?.profile);
  const loaded = data !== null;

  // Keep the address and the state consistent: no app pages without a profile, no onboarding with one.
  useEffect(() => {
    if (!loaded) return;
    if (!hasProfile && path.startsWith('/app')) navigate('/start');
    if (hasProfile && path === '/start') navigate('/app');
  }, [loaded, hasProfile, path, navigate]);

  if (path === '/') return <Landing onStart={() => navigate(hasProfile ? '/app' : '/start')} />;
  if (!loaded) return null;

  if (!hasProfile) {
    return (
      <Onboarding onStart={(name, companion) => void start(name, companion).then(() => navigate('/app'))} />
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
