import { useCallback, useEffect, useState } from 'react';

/**
 * A router small enough to read in one sitting: the current path, and a way to
 * change it. The Worker serves index.html for every path, so deep links work.
 */
export type Navigate = (to: string, options?: { replace?: boolean }) => void;

export function usePath(initial = '/'): [string, Navigate] {
  const [path, setPath] = useState(() =>
    typeof window === 'undefined' ? initial : window.location.pathname,
  );

  useEffect(() => {
    const onPop = () => setPath(window.location.pathname);
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  const navigate = useCallback<Navigate>((to, options = {}) => {
    if (to !== window.location.pathname) {
      // A redirect replaces the current entry, so the Back button does not bounce off it.
      if (options.replace) window.history.replaceState(null, '', to);
      else window.history.pushState(null, '', to);
    }
    setPath(to);
    window.scrollTo(0, 0);
  }, []);

  return [path, navigate];
}
