# @privatmemo/web

The PrivatMemo web app. A single-page React app, built with Vite, that keeps all of the user's data in the browser.

## What is in it

| Path                                             | What it does                                                                                                                                                                |
| ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/storage/`                                   | `AppStore`, the one interface for the user's data, with an IndexedDB store and an in-memory store that pass the same tests                                                  |
| `src/lib/api.ts`                                 | Client for the edge API: stream parsing, an idle timeout, and distinct outcomes for "no model", "quota used" and "offline"                                                  |
| `src/lib/chatController.ts`                      | The recall, reply, learn loop behind every message, and the record of what left the browser                                                                                 |
| `src/lib/coordination.ts`                        | Keeps several open tabs from working against each other: changes take turns (Web Locks) and tabs tell each other (BroadcastChannel)                                         |
| `src/state.tsx`                                  | The React context with all app state and actions                                                                                                                            |
| `src/pages/`                                     | Landing, onboarding, chat, memory, usage, and "How it works"                                                                                                                |
| `src/components/`                                | The Memory Inspector, the shell with navigation and the guided tour                                                                                                         |
| `src/embedding/`                                 | The sentence model: verified download, encoder (tokenizer, ONNX Runtime on WebAssembly, pooling), the worker it runs in, and the switch between the model and word matching |
| `calibration/`                                   | The labelled sentences, the rules that choose the similarity cut-offs, and the report they produce (`pnpm calibrate`)                                                       |
| `model.manifest.json`, `scripts/fetch-model.mjs` | The pinned model files with their checksums, and the script that downloads and verifies them                                                                                |
| `public/_headers`                                | Security headers, including the Content-Security-Policy                                                                                                                     |

## Rules this app keeps

- **Nothing behind `AppStore` talks to a server.** The only network calls are in `src/lib/api.ts`, and they go to the app's own origin.
- **What leaves the browser is recorded with the reply.** The reply's `Inspection` holds the memories used, the memories sent for extraction, the size of what was sent and which model answered. It is written before the extraction request is made, and the Memory Inspector shows it.
- **Writes to stored data take turns, across tabs too, and never wait for the network.** Each write starts from what storage holds at that moment, not from a tab's own copy, and tells the other tabs to look again. A reply belongs to the data it was started on: if another tab erases or replaces that data meanwhile, the reply is not stored. Within one tab, the controls that forget, import, erase or switch companion are disabled while a reply is being written.
- **The model is an improvement, never a requirement.** The app starts on word matching and moves to the sentence model when it has loaded. Every failure of the model, at load or later, ends on word matching, and a turn that falls back does not overwrite the model's stored vectors. A message that is mostly in a script the model cannot read is matched by words too. The model starts loading when the app shell is shown, not on the landing page.
- **No claim without code.** Planned features carry a "Planned" tag, illustrations are labelled as examples, and no benchmark number is shown before it is measured.

## Development

```bash
pnpm --filter @privatmemo/web dev       # http://localhost:5173, proxies /api to the Worker on 8787
pnpm --filter @privatmemo/web build     # output in dist/, served by the Worker in production
pnpm fetch-model                        # the sentence model, into public/models/ (not committed)
pnpm calibrate                          # measure both embedders and rewrite calibration/REPORT.md
```

Fonts come from `@fontsource-variable/*` packages and are bundled, so the page loads nothing from a font service. Assets are never inlined as `data:` URIs, because the Content-Security-Policy only allows fonts from the app's own origin.
