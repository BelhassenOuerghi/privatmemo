# @privatmemo/e2e

Browser tests. They drive the app the way it is deployed: the built web app, served by the Worker under `wrangler dev` with its real security headers, in headless Chromium.

```bash
pnpm fetch-model    # once: the sentence model, so the tests for recall by meaning can run
pnpm build
pnpm e2e
```

The first run also needs the browser: `pnpm --filter @privatmemo/e2e exec playwright install chromium`.

## What they cover

| File                        | What it checks                                                                                                                                                                                                                                                     |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `tests/walkthrough.spec.ts` | Starting without an account, the Back button, a fact that is saved and then replaced, a reload, forget and undo, export in one browser and import in another, erase, phone width                                                                                   |
| `tests/recall.spec.ts`      | Recall by meaning with the model loaded from the app's own origin; word matching before the model is ready, for a message in a script it cannot read, and when the model file is missing; and that none of these overwrites the vectors the model stored           |
| `tests/tabs.spec.ts`        | Two tabs on the same storage: an erase in one takes effect at once, also if that tab is then closed, and a reply being written in the other does not come back; Undo is withdrawn after an erase elsewhere; each tab shows what the other changed without a reload |
| `tests/app.ts`              | The shared steps, and a watch that runs in every test: a request to any other origin, a page error or a Content-Security-Policy violation fails the test. One test tries exactly that and is expected to fail, so the watch is itself tested                       |

## What they do not cover

No model provider is configured, so every reply is the scripted one. Replies written by a model, streaming, and the quota under load are not exercised here. Only Chromium is tested.
