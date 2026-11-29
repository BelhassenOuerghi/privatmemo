// `wrangler dev` refuses to start when the assets directory is missing, which is the
// case on a fresh clone before the web app has been built. In development the web app
// is served by Vite, so an empty directory is all the Worker needs here.
import { mkdirSync } from 'node:fs';

mkdirSync(new URL('../../web/dist', import.meta.url), { recursive: true });
