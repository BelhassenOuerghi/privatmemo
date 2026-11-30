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

A provider is used only when it can be reached **and** its model id is configured. Model ids live in `wrangler.jsonc`, not in code, because providers rename and retire models often.

- **Groq and OpenRouter** are reached over HTTPS with a secret key.
- **Workers AI** is reached through the Worker's own [binding](https://developers.cloudflare.com/workers-ai/configuration/bindings/), so it has no key to create or store. On a deployed Worker it is used as soon as `WORKERS_AI_MODEL` is set, and leaving that empty turns it off.

`/api/health` reports a provider as `ready` when it is configured. It does not call the model, so `ready` is not a promise that the provider answers.

When no provider is ready, `/api/chat` answers `503 {"error":"no_model"}`, and when every ready provider fails it answers `503 {"error":"providers_unavailable"}`. Either way the browser writes a scripted reply itself and says so, so the app keeps working with no model at all.

## The free allowance of Workers AI

Every Cloudflare plan includes [10,000 neurons a day](https://developers.cloudflare.com/workers-ai/platform/pricing/). On the Workers Free plan there is no paid use beyond that, so Workers AI cannot cost anything there. On the Workers Paid plan, use beyond the allowance is billed.

What the allowance buys was measured on the configured model, `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, with this app's own prompts. The binding reports the neurons of each request, and they matched the listed rates:

| Request                                           | Prompt tokens | Reply tokens | Neurons |
| ------------------------------------------------- | ------------: | -----------: | ------: |
| A chat reply                                      |           138 |           71 |    18.2 |
| Extraction from a message, with nothing known yet |           286 |           73 |    22.6 |
| Extraction from a message, three memories known   |           297 |           34 |    14.9 |

A message that is answered and then searched for memories cost 33 to 41 neurons in these cases, which puts the allowance at roughly 250 to 300 such messages a day. Three requests are examples, not a distribution, and long replies cost more: one at the 400-token limit is about 82 neurons before its prompt is counted. Either way the allowance runs out long before the request ceiling does, since `DAILY_LIMIT_TOTAL` is 3,000 requests a day.

When the allowance is used up, Cloudflare [documents](https://developers.cloudflare.com/workers-ai/platform/errors/) a `429` with the code 3036. That has not been observed here. The Worker would treat it like any other refusal: the next provider is tried, and if none answers the reply is scripted. Its logs keep the status and not the code, so they cannot tell a used-up allowance from a busy model ([#40](../../../../issues/40)).

## When a Workers AI model is busy

A busy model holds a request in a queue. It can be asked to refuse at once instead, with [`rejectIfBusy`](https://developers.cloudflare.com/workers-ai/features/reject-if-busy/), and then answers `429`.

The Worker asks for that only when a later provider is ready to take over, so that provider is tried while the visitor is still waiting. The last provider in line is left to queue the request: nobody can answer in its place, and a late reply is better than a scripted one. With the default configuration Workers AI is the only provider, so the option is not sent.

What was measured, on one evening (30 November 2026), with one prompt, against the configured model through the binding of a Worker running locally:

- **Requests do stall.** Allowed to wait, 2 of 14 took nine seconds or more before the response began, one of them more than 25. Earlier the same evening, through this API, 3 of 21 chat requests had no first word after 15 seconds: two were given up on and one answered after 17.
- **What the option does for this model was not observed.** With it, 28 of 28 responses began within a second and none was refused. Refusing is all the option does, so these 28 requests contain no case where it acted, and the difference from the 14 can be chance.
- **The option does make a busy model refuse.** Another model, `@cf/meta/llama-4-scout-17b-16e-instruct`, answered `429` to eight requests out of eight, in about a tenth of a second each.
- **A response that has begun can still be slow.** In both groups some replies took several seconds, up to about twelve, to produce their first word.

So with one provider nothing shortens a stall: the request is given up on after 15 seconds and the reply is scripted. A second provider is what would change that.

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
cp .dev.vars.example .dev.vars              # optional: add provider keys
pnpm --filter @privatmemo/api dev           # needs no Cloudflare account; Workers AI is off
curl http://localhost:8787/api/health
```

Workers AI has no local version. To develop against the real one, sign in with `wrangler login` and start the API with `pnpm --filter @privatmemo/api run dev:ai` instead. Its replies then count against the account's daily allowance.

## Deploying

```bash
pnpm build                                   # builds the web app into apps/web/dist
pnpm --filter @privatmemo/api run deploy     # publishes the Worker with those assets
wrangler secret put GROQ_API_KEY             # optional: a provider with a key, once per secret
```

Workers AI needs nothing after the deploy: the binding is part of the Worker's configuration.
