# @privatmemo/api

The PrivatMemo edge API: one Cloudflare Worker that serves the built web app and three small endpoints.

It is stateless with respect to users. It never stores a message, a memory or an account. The only thing it keeps is a daily request counter per visitor, keyed by a salted hash.

## Endpoints

| Endpoint            | What it does                                                                              |
| ------------------- | ----------------------------------------------------------------------------------------- |
| `GET /api/health`   | Which model providers are ready, and how many requests the visitor has left today         |
| `POST /api/chat`    | Forwards the prompt the browser assembled to a model and streams the reply back           |
| `POST /api/extract` | Asks a model which memories one user message contains, and returns them as validated JSON |

`/api/chat` answers with server-sent events: a `meta` event naming the provider and model, `delta` events with text, then `done` (with token counts when the provider reports them) or `error`.

## Provider fallback

Providers are tried in a fixed order: Groq, Cloudflare Workers AI, OpenRouter. The first one that accepts the request writes the reply. A provider that is rate limited, down or slow to connect is skipped. Falling back is only possible before the first byte of a reply.

A provider is used only when its secret key **and** its model id are both configured. Model ids live in `wrangler.jsonc`, not in code, because providers rename and retire models often.

When no provider is ready, `/api/chat` answers `503 {"error":"no_model"}` and the browser writes a scripted reply itself, so the app keeps working with no keys at all.

## Quota

Each visitor gets a number of requests per UTC day, and there is a ceiling for all visitors together. Both are enforced by a Durable Object, one instance per day, because that is the free Cloudflare primitive that gives exact counters without races. The instance deletes its own storage two days later.

## What is logged

Errors are logged with the path and the error message. Request bodies are never logged.

## Local development

```bash
cp .dev.vars.example .dev.vars   # optional: add provider keys
pnpm --filter @privatmemo/api dev
curl http://localhost:8787/api/health
```

## Deploying

```bash
pnpm build                                   # builds the web app into apps/web/dist
pnpm --filter @privatmemo/api run deploy     # publishes the Worker with those assets
wrangler secret put GROQ_API_KEY             # once per secret
```
