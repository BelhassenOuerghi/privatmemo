import { useCallback, useEffect, useState } from 'react';

/**
 * A router small enough to read in one sitting: the current path, and a way to
 * change it. The Worker serves index.html for every path, so deep links work.
 */
export function usePath(initial = '/'): [string, (to: string) => void] {
  const [path, setPath] = useState(() =>
    typeof window === 'undefined' ? initial : window.location.pathname,
  );

  useEffect(() => {
    const onPop = () => setPath(window.location.pathname);
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const navigate = useCallback((to: string) => {
    if (to !== window.location.pathname) window.history.pushState(null, '', to);
    setPath(to);
    window.scrollTo(0, 0);
  }, []);

  return [path, navigate];
}
