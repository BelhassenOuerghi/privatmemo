import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // In development the API runs separately under `wrangler dev`.
    proxy: { '/api': 'http://localhost:8787' },
  },
  build: {
    outDir: 'dist',
    // Never inline assets as data: URIs. The Content-Security-Policy only allows fonts from this origin,
    // and an inlined font would be blocked by it.
    assetsInlineLimit: 0,
    sourcemap: true,
  },
});
