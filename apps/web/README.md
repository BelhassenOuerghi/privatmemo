# @privatmemo/web

The PrivatMemo web app. A single-page React app, built with Vite, that keeps all of the user's data in the browser.

## What is in it

| Path                                             | What it does                                                                                                                                                                |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/storage/`                                   | `AppStore`, the one interface for the user's data, with an IndexedDB store and an in-memory store that pass the same tests                                                  |
| `src/lib/api.ts`                                 | Client for the edge API: stream parsing, an idle timeout, and distinct outcomes for "no model", "quota used" and "offline"                                                  |
| `src/lib/chatController.ts`                      | The recall, reply, learn loop behind every message, and the record of what left the browser                                                                                 |
| `src/lib/activity.ts`                            | Which tab is in use: the Web Locks API where there is one, a BroadcastChannel otherwise                                                                                     |
| `src/state.tsx`                                  | The React context with all app state and actions                                                                                                                            |
| `src/pages/`                                     | Landing, onboarding, chat, memory, usage, and "How it works"                                                                                                                |
| `src/components/`                                | The Memory Inspector, the shell with navigation and the guided tour                                                                                                         |
| `src/embedding/`                                 | The sentence model: verified download, encoder (tokenizer, ONNX Runtime on WebAssembly, pooling), the worker it runs in, and the switch between the model and word matching |
| `calibration/`                                   | The labelled sentences, the rules that choose the similarity cut-offs, and the report they produce (`pnpm calibrate`)                                                       |
| `benchmark/`                                     | The retrieval benchmark on a public dataset: loader, retrieval methods, metrics with bootstrap intervals, and the results they produce (`pnpm benchmark`)                   |
| `model.manifest.json`, `scripts/fetch-model.mjs` | The pinned model files with their checksums, and the script that downloads and verifies them                                                                                |
| `public/_headers`                                | Security headers, including the Content-Security-Policy                                                                                                                     |

## Rules this app keeps

- **Nothing behind `AppStore` talks to a server.** The only network calls are in `src/lib/api.ts`, and they go to the app's own origin.
- **What leaves the browser is recorded with the reply.** The reply's `Inspection` holds the memories used, the memories sent for extraction, the size of what was sent and which model answered. It is written before the extraction request is made, and the Memory Inspector shows it.
- **One tab is in use at a time.** The tab that was opened or used last may change stored data; any other tab is paused, changes nothing, and gives up a reply it was writing. There are no concurrent writers to reconcile. Within the tab in use, the controls that forget, import, erase or switch companion are disabled while a reply is being written.
- **The model is an improvement, never a requirement.** The app starts on word matching and moves to the sentence model when it has loaded. Every failure of the model, at load or later, ends on word matching, and a turn that falls back does not overwrite the model's stored vectors. A message that is mostly in a script the model cannot read is matched by words too. The model starts loading when the app shell is shown, not on the landing page.
- **No claim without code.** Planned features carry a "Planned" tag, and partly built ones an "In part" tag with what is still missing. Illustrations are labelled as examples. The app repeats no benchmark figure: it says in words what came out and links to the results in the repository.

## Development

```bash
pnpm --filter @privatmemo/web dev       # http://localhost:5173, proxies /api to the Worker on 8787
pnpm --filter @privatmemo/web build     # output in dist/, served by the Worker in production
pnpm fetch-model                        # the sentence model, into public/models/ (not committed)
pnpm calibrate                          # measure both embedders and rewrite calibration/REPORT.md
pnpm fetch-benchmark-data               # the benchmark dataset, into benchmark/data/ (not committed)
pnpm benchmark                          # run the retrieval benchmark and rewrite benchmark/RESULTS.md
```

Fonts come from `@fontsource-variable/*` packages and are bundled, so the page loads nothing from a font service. Assets are never inlined as `data:` URIs, because the Content-Security-Policy only allows fonts from the app's own origin.
