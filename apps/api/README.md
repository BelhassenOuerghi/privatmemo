# @privatmemo/api

The PrivatMemo edge API: one Cloudflare Worker that serves the built web app and a few small endpoints.

It never stores a message, a memory or an account. It keeps daily counters of requests and of access forms per network address, keyed by a salted hash, and the answers to the access form with the latest day's count of each pass ([Access passes](#access-passes)).

## Endpoints

| Endpoint             | What it does                                                                                 |
| -------------------- | -------------------------------------------------------------------------------------------- |
| `GET /api/health`    | Which model providers are ready, what the network has left today, and what the pass has left |
| `POST /api/chat`     | Forwards the prompt the browser assembled to a model and streams the reply back              |
| `POST /api/extract`  | Asks a model which memories one user message contains, and returns them as validated JSON    |
| `POST /api/access`   | Stores the answers to the access form and returns a new pass                                 |
| `DELETE /api/access` | Deletes the answers of the pass the request carries; the pass stops working                  |

A pass travels in `Authorization: Bearer <pass>`. `/api/chat` and `/api/extract` need one. On those two and on `DELETE /api/access`, a request without a pass, with something there that is not a pass, or with a pass that is not known, is refused with `401`. `/api/health` answers it with `valid: false` instead, and `POST /api/access` ignores the header.

`/api/chat` answers with server-sent events: a `meta` event naming the provider and model, `delta` events with text, then `done` (with token counts when the provider reports them) or `error`.

## Provider fallback

Providers are tried in a fixed order: Groq, Cloudflare Workers AI, OpenRouter. The first one that starts writing a reply keeps it. A provider is skipped when it is rate limited, down, slow to connect, or answers without producing any reply text. Falling back is only possible until the first piece of text: after that the reply is committed to that provider, and if it then goes quiet or breaks off the visitor gets what arrived, marked as cut off.

A provider is used only when it is configured: there is a way to reach it **and** a model id. Model ids live in `wrangler.jsonc`, not in code, because providers rename and retire models often.

- **Groq and OpenRouter** are reached over HTTPS with a secret key.
- **Workers AI** is reached through the Worker's own [binding](https://developers.cloudflare.com/workers-ai/configuration/bindings/), so it has no key to create or store. On a deployed Worker it is used as soon as `WORKERS_AI_MODEL` is set, and leaving that empty turns it off.

`/api/health` reports a provider as `ready` when it is configured. It does not call the model, so `ready` is not a promise that the provider answers.

When no provider is ready, `/api/chat` answers `503 {"error":"no_model"}`, and when every ready provider fails it answers `503 {"error":"providers_unavailable"}`. Either way the browser writes a scripted reply itself and says so, so the app keeps working with no model at all.

## The free allowance of Workers AI

Every Cloudflare plan includes [10,000 neurons a day](https://developers.cloudflare.com/workers-ai/platform/pricing/). On the Workers Free plan there is no paid use beyond that, so Workers AI cannot cost anything there. On the Workers Paid plan, use beyond the allowance is billed.

What the allowance buys was measured on the configured model, `@cf/meta/llama-3.3-70b-instruct-fp8-fast`, with the prompts this app builds. The binding reports the neurons of each request, and they matched the listed rates. Each reply was asked for twice:

| Request                                                    | Prompt tokens | Reply tokens |       Neurons |
| ---------------------------------------------------------- | ------------: | -----------: | ------------: |
| Reply to the first message of a conversation               |           135 |    26 and 28 |   8.9 and 9.3 |
| Reply later on, with four memories and eight earlier turns |           382 |    43 and 44 | 19.0 and 19.2 |
| Extraction from a message, with nothing known yet          |           286 |           73 |          22.6 |
| Extraction from a message, three memories known            |           297 |           34 |          14.9 |

A message that is answered and then searched for memories cost between 32 and 42 neurons in these cases, which puts the allowance at roughly 240 to 310 such messages a day. That is a handful of requests, not a distribution. The replies here were short. The prompt asks for at most 120 words, and a reply at the 400-token limit would be about 82 neurons before its prompt is counted. A plain question is not searched for memories and costs only its reply.

Either way the allowance runs out long before the request ceiling does, since `DAILY_LIMIT_TOTAL` is 3,000 requests a day.

When the allowance is used up, Cloudflare [documents](https://developers.cloudflare.com/workers-ai/platform/errors/) a `429` with the code 3036. That has not been observed here. The Worker would treat it like any other refusal: the next provider is tried, and if none answers the reply is scripted. Its logs keep the status and not the code, so they cannot tell a used-up allowance from a busy model ([#40](../../../../issues/40)).

## When a Workers AI model is busy

A busy model holds a request in a queue. It can be asked to refuse at once instead, with [`rejectIfBusy`](https://developers.cloudflare.com/workers-ai/features/reject-if-busy/), and then answers `429`.

The Worker asks for that only when a later provider is configured to take over, so that provider is tried while the visitor is still waiting. The last provider in line is left to queue the request, since nobody can answer in its place. With the default configuration Workers AI is the only provider, so the option is not sent.

The rule goes by what is configured, not by what works. If the later provider then fails too, the busy model was refused for nothing and the reply is scripted.

### What was measured

All of it on one evening (30 November 2026), through the binding of a Worker running locally. The counts are small: they show what can happen, not how often a visitor will wait.

On the configured model, with one prompt:

- **Requests stall.** Allowed to wait, 2 of 14 took nine seconds or more before the response began, one of them more than 25. Through this API, 3 of 21 chat requests had no first word after 15 seconds: two were given up on and one answered after 17. The 21 include the three of the first conversation that was tried, where the stall was first seen.
- **The option was never seen to act.** With it, 28 of 28 responses began within a second and none was refused. Refusing is all the option does, so the difference from the 14 can be chance.
- **A response that has begun can still be slow.** In both groups some replies took several seconds, up to about twelve, to produce their first word.

On another model, `@cf/meta/llama-4-scout-17b-16e-instruct`:

- **The option refused requests that would have been served.** Sent in turn, six requests without the option all began within a third of a second, and three of the six with it were refused with `429`. In an earlier run eight of eight with the option were refused, in about a tenth of a second each.

That is the reason for the rule. Where nobody can take over, the option can only turn a request that might be served into a scripted reply.

### On the deployed Worker

After the deploy that connected the model, in about an hour and a half around midnight UTC on the night of 30 November 2026, the 21 replies observed over eight short conversations on the live site were all written by the model, each complete in under two seconds. No stall was seen.

That is another hour and another path, with no local Worker in between. It does not show that the stalls above came from running locally, or that they will not happen on the deployed Worker.

### What a visitor waits

A provider is given up on when its response has not begun after 15 seconds, or when it has begun and its first word has not arrived 15 seconds later. With one provider the reply is then scripted.

Whether a second provider would shorten that wait on the configured model is not known. It depends on the model refusing when asked, which it was never seen to do.

## Quota

Each visitor gets a number of requests per UTC day, and there is a ceiling for all visitors together. Both are enforced by a Durable Object, one instance per day, because that is the free Cloudflare primitive that gives exact counters without races.

- **Who counts as one visitor:** an IPv4 address, or an IPv6 /64 prefix, since one subscriber normally holds a whole /64.
- **What is stored:** a counter per visitor, keyed by a hash of that address. The hash is salted with a random value the object creates for itself, which never leaves it. The address is not stored, and the keys cannot be recomputed from outside or linked from one day to the next.
- **Clean-up:** the instance deletes its own storage, salt included, two days later.
- **Refunds:** a request that no provider could serve is not counted.
- **Pausing:** setting `DAILY_LIMIT_TOTAL` to `0` refuses every request.

## Access passes

The access form asks for an email address, how the visitor heard of PrivatMemo, and what they want to test. It is not an account: there is no password, the address is not checked, and nobody is contacted at it. `POST /api/access` stores the answers and returns a pass, a random 43-character token that the browser keeps.

- **What a pass allows:** `DAILY_MESSAGES_PER_PASS` messages per UTC day (20 in `wrangler.jsonc`). A message is one reply. When the day's replies are used, `/api/chat` answers `429` with `reason: "pass"`. The memory extraction that follows a reply is allowed once per reply served the same UTC day, so a pass cannot be spent on extractions alone; an extraction with no such reply waiting answers `409` with `error: "no_reply"`. That includes the extraction of a reply served just before midnight UTC, which the app then does with its rules instead.
- **Other limits still apply:** a request with a pass is also counted against its network address ([Quota](#quota)). Whatever the pass was charged is given back when that limit refuses the request, when no provider answers, and when a later step fails, the counter included.
- **Forms:** at most `DAILY_FORMS_PER_NETWORK` per network per UTC day (5 unless set), and 500 for everyone together, counted by the same Durable Object as the quota under keys of their own. For forms an IPv6 network is a /48, which one customer is often given whole. A refused form answers `429`. A malformed one is refused with `400` before it is counted. The answers may not contain control characters (line breaks, terminal escape sequences) or the marks that reorder text, and are stored in Unicode normal form C.
- **What is stored:** in the D1 database `privatmemo-access`, one row per pass: the three answers, the time of the form, and the count of replies and extractions of the last UTC day the pass was used, which also records that day. The pass itself is not stored, only its SHA-256 hash, so a copy of the table cannot be used to send messages. No network address is stored with it.
- **Where:** the database was created in the EU jurisdiction (`wrangler d1 info privatmemo-access` shows `jurisdiction: eu`), so it runs and stores its data in the EU. The Worker that receives the form runs at the Cloudflare location nearest the visitor, which may be outside the EU, and reading the answers with `wrangler` brings them to wherever that runs.
- **Deletion:** `DELETE /api/access` removes the row of the pass it is given. A scheduled job runs daily at 03:41 UTC and removes the rows whose form is more than 365 days old. D1 keeps a point-in-time history of the database (Time Travel), which cannot be turned off: for 7 days on the Workers Free plan and 30 on the Paid plan, the account owner could restore a deleted row.
- **Requests without a pass:** `/api/chat` and `/api/extract` refuse them with `401`, before anything is counted. The web app does not send them: without a pass it writes a scripted reply and sends nothing.

The form is a speed bump, not an identity check. The address is not verified, and the form can be filled again from another network. What bounds the spending is the per-network and total limits.

## Limits on input

A request body over 64 kB is refused with `413` while it is being read, without being buffered. A conversation may have at most 40 messages of 6,000 characters each and 24,000 characters in total.

## What is logged

Errors are logged with the path and the error message, and provider failures with the provider's name and HTTP status. Request bodies are never logged, and neither is a provider's own error text, which can echo the prompt. The daily clean-up logs how many rows it removed, nothing else.

## Local development

```bash
cp .dev.vars.example .dev.vars              # optional: add provider keys
pnpm --filter @privatmemo/api dev           # needs no Cloudflare account; Workers AI is off
curl http://localhost:8787/api/health
```

Workers AI has no local version. To develop against the real one, sign in with `wrangler login` and start the API with `pnpm --filter @privatmemo/api run dev:ai` instead. Its replies then count against the account's daily allowance.

Both scripts first apply the migrations in `migrations/` to a local copy of the database, kept under `.wrangler/`. To look at it:

```bash
pnpm --filter @privatmemo/api exec wrangler d1 execute DB --local --command "SELECT * FROM access"
```

## Deploying

```bash
pnpm build                                   # builds the web app into apps/web/dist
pnpm --filter @privatmemo/api run deploy     # applies new migrations, then publishes the Worker with those assets
wrangler secret put GROQ_API_KEY             # optional: a provider with a key, once per secret
```

Workers AI needs nothing after the deploy: the binding is part of the Worker's configuration.

The database is part of the configuration too, by its id in `wrangler.jsonc`. A copy of this project deployed to another account needs a database of its own first, and its id in place of this one:

```bash
pnpm --filter @privatmemo/api exec wrangler d1 create privatmemo-access --jurisdiction eu
```

To read the answers to the access form on the deployed database:

```bash
pnpm --filter @privatmemo/api exec wrangler d1 execute DB --remote \
  --command "SELECT created_at, email, heard_from, wants_to_test FROM access ORDER BY created_at DESC"
```

A token used to deploy from CI needs the D1 Edit permission as well as Workers Scripts Edit, because the deploy applies migrations. The "Edit Cloudflare Workers" token template does not include it.
