# @privatmemo/e2e

Browser tests. They drive the app the way it is deployed: the built web app, served by the Worker under `wrangler dev` with its real security headers, in headless Chromium. One thing differs from the deployment: the Worker is started without a connection to Cloudflare and with every provider's model id emptied, so the tests need no account and never depend on what a model answers, whatever keys are in `apps/api/.dev.vars`.

```bash
pnpm fetch-model    # once: the sentence model, so the tests for recall by meaning can run
pnpm build
pnpm e2e
```

The first run also needs the browser: `pnpm --filter @privatmemo/e2e exec playwright install chromium`.

## What they cover

| File                        | What it checks                                                                                                                                                                                                                                                                                |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/walkthrough.spec.ts` | Starting without an account, the Back button, a fact that is saved and then replaced, a reload, forget and undo, export in one browser and import in another, erase, phone width                                                                                                              |
| `tests/recall.spec.ts`      | Recall by meaning with the model loaded from the app's own origin; word matching before the model is ready, for a message in a script it cannot read, and when the model file is missing; and that none of these overwrites the vectors the model stored                                      |
| `tests/tabs.spec.ts`        | One tab in use at a time: a second tab takes over and the first pauses, takes over again when asked, and carries on when the other is closed; an erase in the tab in use is final, and a reply that was being written in the paused tab is neither stored nor followed by any further request |
| `tests/app.ts`              | The shared steps, and a watch that runs in every test: a request to any other origin, a page error or a Content-Security-Policy violation fails the test. One test tries exactly that and is expected to fail, so the watch is itself tested                                                  |

## What they do not cover

No model provider is used, so replies are the scripted ones, except in the tests in `tabs.spec.ts` that put a stand-in model in front of the page. Replies written by a real model, streaming over a real connection, and the quota under load are not exercised here. Only Chromium is tested.
