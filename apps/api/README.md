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

Providers are tried in a fixed order: Groq, Cloudflare Workers AI, OpenRouter. The first one that starts writing a reply keeps it. A provider is skipped when it is rate limited, down, slow to connect, or answers without producing any reply text. Falling back is only possible until the first piece of text: after that the reply is committed to that provider, and if it then goes quiet or breaks off the visitor gets what arrived, marked as cut off.

A provider is used only when its secret key **and** its model id are both configured. Model ids live in `wrangler.jsonc`, not in code, because providers rename and retire models often.

When no provider is ready, `/api/chat` answers `503 {"error":"no_model"}` and the browser writes a scripted reply itself, so the app keeps working with no keys at all.

## Quota

Each visitor gets a number of requests per UTC day, and there is a ceiling for all visitors together. Both are enforced by a Durable Object, one instance per day, because that is the free Cloudflare primitive that gives exact counters without races.

- **Who counts as one visitor:** an IPv4 address, or an IPv6 /64 prefix, since one subscriber normally holds a whole /64.
- **What is stored:** a counter per visitor, keyed by a hash of that address. The hash is salted with a random value the object creates for itself, which never leaves it. The address is not stored, and the keys cannot be recomputed from outside or linked from one day to the next.
- **Clean-up:** the instance deletes its own storage, salt included, two days later.
- **Refunds:** a request that no provider could serve is not counted.
- **Pausing:** setting `DAILY_LIMIT_TOTAL` to `0` refuses every request.

## Limits on input

A request body over 64 kB is refused with `413` while it is being read, without being buffered. A conversation may have at most 40 messages of 6,000 characters each and 24,000 characters in total.

## What is logged

Errors are logged with the path and the error message, and provider failures with the provider's name and HTTP status. Request bodies are never logged, and neither is a provider's own error text, which can echo the prompt.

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
