# PrivatMemo

[![CI](https://github.com/BelhassenOuerghi/privatmemo/actions/workflows/ci.yml/badge.svg)](https://github.com/BelhassenOuerghi/privatmemo/actions/workflows/ci.yml)
![licence](https://img.shields.io/badge/licence-MIT-green)

**AI companions whose memory stays with you.**

PrivatMemo is a chat app with persistent companions: a mentor, a language partner, an interview coach, or one you define. What makes it different is how it treats memory.

- **You can see it.** Every reply shows which memories it used, how each one scored, what was saved from your message, and what was sent to the model.
- **You own it.** The memory lives in your browser. You can correct it, delete it, and download all of it as one file.
- **It is measured.** A benchmark on a public dataset compares its way of finding memories with simpler ones and reports what came out, including what goes against it. The rest of the benchmark is on the roadmap, and no number is claimed before it exists.

It is free, open source and non-commercial, and it is designed to run entirely on free tiers.

**Try it:** [privatmemo.ouerghibelhassen.workers.dev](https://privatmemo.ouerghibelhassen.workers.dev). The app works at once, with scripted replies. Replies written by a language model on Cloudflare Workers AI come with free credits from a short form (an email address, how you heard of PrivatMemo, what you want to test): 20 messages a day, for as long as a free daily allowance lasts that all visitors share. Before the form, and whenever no model answers, the companion gives a scripted reply and says so.

## Status

This file only claims what is merged and, for the live site, what was checked there.

| Stage             | What it delivers                                                                                                       | Status                                                                                                                                                                                                                                                                                                                                                                          |
| ----------------- | ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Live demo      | Memory engine with recall by meaning on the device, edge API with provider fallback, web app with the Memory Inspector | Built and [deployed](https://privatmemo.ouerghibelhassen.workers.dev). Replies are written by a model on Cloudflare Workers AI for visitors with free credits from the access form, with a scripted reply otherwise                                                                                                                                                             |
| 2. Benchmark      | Reproducible comparison against simpler memory approaches                                                              | Retrieval over raw turns and over the dataset's extracted statements: built, with [results](apps/web/benchmark/RESULTS.md). The app's own extracted memories and answer accuracy: planned ([#9](../../issues/9)), they need a model for several thousand requests, more than a week of the free allowance                                                                       |
| 3. Trained models | A recall ranker and a "worth remembering" classifier, run in the browser                                               | Both are trained and evaluated on the benchmark's data, with results for the [ranker](research/ranker/RESULTS.md) and the [classifier](research/salience/RESULTS.md). Neither is in the app: the ranker is fitted on another kind of text ([#28](../../issues/28)), and the classifier is not shown to be a better gate at the cost of the app's gate ([#32](../../issues/32)). |
| 4. Extras         | A fully on-device private mode. A memory map and consolidation are ideas without an issue yet.                         | Planned ([#12](../../issues/12))                                                                                                                                                                                                                                                                                                                                                |

The live site at [privatmemo.ouerghibelhassen.workers.dev](https://privatmemo.ouerghibelhassen.workers.dev) runs on Cloudflare's free plan. It is the build of `main` that was last deployed by hand, so it can be behind `main`: deploying on every merge waits for two repository secrets ([#7](../../issues/7)), which is what is still open inside Stage 1. Its configuration differs from `main`'s in one place: the last deploy left OpenRouter's model id empty (`--var OPENROUTER_MODEL:`), so `/api/health` lists OpenRouter as not configured and Workers AI is the only provider there. A deploy without that flag would use `main`'s setting. How OpenRouter should be used is [#42](../../issues/42).

What has and has not been verified: the whole app has been run locally (the Worker under `wrangler dev` serving the built web app) and driven end to end in a headless browser by the tests in [`e2e`](e2e), which CI runs on every change. They cover the whole flow, recall by meaning with the real model, and each fallback, and they fail on any request to another origin or any Content-Security-Policy violation. Only Chromium is tested. Those tests run without a model, so every reply in them is the scripted fallback. Replies written by a real model were checked outside CI, with the Worker running locally against Workers AI and a browser driven by a script: replies arrived as they were written, memories were extracted from a message by the model, and a new fact replaced an older one. One of the three messages in that session got no answer in time and was given a scripted reply. Stalls like that were then counted, on that one evening. The counts are in the [API's notes](apps/api/README.md#when-a-workers-ai-model-is-busy), and they do not say how often a visitor will wait. On the live site, these were checked with a browser driven by a script, after the deploy that connected the model: onboarding (a first name); replies written by the model; memories extracted from a message by the model, and a new fact replacing an older one; a memory found by meaning, "Works as a physician" for a question about "a doctor like me"; the daily quota counting down; the security headers; and that no request goes to another origin. Over eight short sessions, in about an hour and a half around midnight UTC on the night of 30 November 2026, the 21 replies that were observed were all written by the model, each in under two seconds, and no stall like those counted earlier was seen. After the deploy that added the access form, one scripted session on 1 December 2026, around 20:47 UTC, checked the following:

- Before the form, the only request to the API was the status check (`GET /api/health`), without a pass, and the reply was scripted.
- The form gave the browser a pass, and the sidebar showed 20 of 20 model messages left today.
- One reply came from the model in 0.95 s. The model extracted a memory from the message ("Lives in Berlin", replacing "Lives in Lisbon"), and the Usage page then showed 19 left.
- "Delete my answers" removed the row, and the server then reported the pass as not valid (`valid: false`). The access table in the database had no rows afterwards (counted, not read).
- No request went to another origin.

Nothing rechecks the live site after a later deploy.

## How it works

```mermaid
flowchart LR
  subgraph Browser["Your browser"]
    UI["Web app (React)"]
    Engine["Memory engine<br/>extract, score, recall, reconcile"]
    Model["Sentence model<br/>WebAssembly, in a worker"]
    Engine <--> Model
    DB[("IndexedDB<br/>memories, conversations")]
    UI <--> Engine
    Engine <--> DB
  end
  subgraph Edge["Cloudflare Worker"]
    API["/api/chat<br/>/api/extract<br/>/api/health<br/>/api/access"]
    Quota[("Durable Object<br/>daily request counter")]
    Access[("D1, in the EU<br/>access form answers")]
    API <--> Quota
    API <--> Access
  end
  Providers["Model providers<br/>Groq, Workers AI, OpenRouter"]
  UI -- "prompt for one reply" --> API
  API -- "first provider that writes" --> Providers
```

Every message goes through the same loop:

1. **Recall.** The message is turned into a vector in the browser and the stored memories are ranked: `score = 0.5 × relevance + 0.2 × recency + 0.3 × importance`. A memory below a relevance cut-off is not eligible, however recent or important it is.
2. **Reply.** The companion's description, the user's first name, the recalled memories and the recent turns are sent to the Worker, which forwards them to the first model provider that starts writing. If none can be reached, the browser writes a scripted reply and says so. Requests to a model carry an access pass, which the browser gets from a three-question form (email address, how the visitor heard of PrivatMemo, what they want to test) and which allows a number of messages per day. Without one, nothing is sent and the reply is scripted.
3. **Learn.** If the message mentions the user (I, me, my) and is not a plain question, memories are extracted from it: by a model when one is available (a second request, carrying the message and the id and text of at most eight stored memories that look related to it), otherwise by rules in the browser. The result is reconciled with what is known. A repeat reinforces a memory. A new value for the same slot (a new city), an exact denial, or a replacement the model flags replaces the old memory, which is kept and marked as replaced. Anything else is added, so some contradictions end up stored side by side.

Each step is recorded with the reply. That record is what the Memory Inspector shows: the memories used, the memories sent for extraction, the size of what was sent, and which model answered.

### Recall by meaning, on the device

Relevance comes from a sentence-embedding model, [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache-2.0), that runs in the browser. It connects "What should a doctor like me read?" with "Works as a physician", which matching words cannot do.

- **Served from the app's own origin.** The 22 MiB quantised model and the 14 MiB WebAssembly runtime are static files of the app, so the Content-Security-Policy stays at `connect-src 'self'`, and the text being embedded never leaves the device.
- **Verified before use.** The model files are pinned to one upstream revision. `pnpm fetch-model` checks size and SHA-256 when it downloads them, and the browser checks them again before it runs them.
- **Off the main thread.** The model runs in a worker. Tokenizing, one sequence per run, mean pooling and normalisation are written out in [`apps/web/src/embedding`](apps/web/src/embedding) rather than taken from a pipeline library, and a test checks the result against the reference implementation.
- **Never required.** The app starts on word matching, which needs nothing downloaded, and moves to the model once it has loaded. If the model cannot load, or stops working, the app stays on word matching and says so on its "How it works" page. A turn that falls back never overwrites the vectors the model has stored.
- **Cut-offs set by rule, and reported with their limits.** How similar is "relevant", "related" or "the same statement" differs per embedder. For the model, the three cut-offs are chosen by stated rules on a small labelled set, and CI regenerates [`calibration/REPORT.md`](apps/web/calibration/REPORT.md) on every change. The report says how firm each choice is, and what the model cannot do: it scores "Has a meeting on Monday" and "Has a meeting on Tuesday" at 0.94, so it is not trusted to decide that two statements are the same.
- **English, and kept to it.** The model reads English. In a script it cannot read, every unrelated memory would pass as relevant, so a message that is mostly in another script is matched by words instead, and the extractor is asked to write what it stores in English. That keeps recall from going wrong; it does not make it work. For a message in another language the app recalls little, and the rules that decide what is worth remembering are English too, so it learns little from one.

### What the benchmark says so far

Two parts of the benchmark are in. Both use [LoCoMo](https://github.com/snap-research/locomo), ten long conversations with close to two thousand questions that each name the turns holding their answer. One searches the turns themselves. The other searches the short statements a language model wrote about the speakers, which the dataset comes with and which are the kind of thing the app stores. The full [results](apps/web/benchmark/RESULTS.md) are regenerated by CI on every change. In short:

- **Searching what was said, plain word matching (BM25) finds more than the sentence model the app uses**, by more than the noise between conversations, at the top 4 the app itself takes and at the top 10. Fusing the two rankings is not distinguishable from BM25 alone at those cuts. Adding their scores is better than BM25 there.
- **Searching extracted statements, the sentence model does much better than it does on turns.** That is counted two ways: by whether the statements found cite the turns that hold the answer, which is generous to statements, and by whether the words of the dataset's answer are in what was found, which is crude. Both agree. Against the best method searching turns, the two scores added, it is not ahead. By the first count it is level. By the second it is behind when as many turns are taken as statements, and level when as many words are, since a turn is the longer of the two. About a quarter of the questions cannot be answered from the statements at all, because a turn that answers them was not made into one.
- **Among statements the sentence model finds more than BM25 from the top 4 on, by the first count.** The second confirms it at the top 10 and not at the top 4.
- **Whether recall should add word matching to the model is not settled, and there is now a measured candidate** ([#28](../../issues/28)). In the order of memories it changes little at the top 4 the app takes: not among the benchmark's statements, and not on the project's own [calibration](apps/web/calibration/REPORT.md) messages. But the app does not hand over the first four as they come. It first drops what is under a floor on relevance, and on the calibration messages that loses 8 of the 36 relevant memories. Letting a memory through when it also shares a word with the message brings back 2 of them, both for questions that ask for a memory outright, and hands over 5 more irrelevant memories across the 37 messages. Which of the two matters more depends on what people ask, and no data here says that.
- **The app's ranking formula adds recency and importance to the sentence model, and that costs a great deal on this data**, searching turns or statements, by either count. The learned ranker below looks at it.
- One choice was made after seeing results, and the report says so: each turn is searched with its speaker's name in front, as is usual for dialogue. With the bare text the sentence model does worse against BM25, not better. Statements name the person they are about and are searched as they are.
- What it does not say yet: how the app's own extracted memories compare, since the statements here are the dataset's, and whether a model then answers correctly. Both need a model for several thousand requests, more than a week of the free allowance the live site runs on, and are the rest of this stage.

### What a learned ranker says

The benchmark's scores were used to learn the weights that the app sets by hand. The [results](research/ranker/RESULTS.md) are from conversations the ranker did not see: each of the ten is scored by a ranker fitted on the other nine. The benchmark searches a turn with its speaker's name in front, a choice it made after its first results, so everything is reported with and without the name.

- **With the speaker's name, adding the word-matching score to the model's beats the best single method, and that takes no learning.** With each score standardised within the question and the two simply added, more is found than with BM25 alone, at the top 4 the app takes and at the top 10, by more than the noise between conversations. Fusing the two by rank had not done that. On the bare text it does not hold: there the sum is not ahead of BM25.
- **With the speaker's name, learning the weights adds to that at the top 10 and not at the top 4.** On the bare text the learned ranker's gain over BM25 is about half as large, and borderline, and at the top 4 it comes from the learning.
- **Learning the app's own two weights, for the model and for recency, does no better than the model alone.** The fit gives recency a negative weight, where the app's formula gives it a fifth of the score, and the result hardly depends on that weight unless it is large and positive.
- It is a ranker for raw conversation turns, and it is not in the app. The app ranks extracted statements with an importance each, which this data does not have. Whether any of this carries over is the open question ([#28](../../issues/28)).

### What a learned classifier says

Before a message goes to the model that extracts memories, a hand-written score decides whether it is worth sending. A classifier on the sentence vector was trained to do that instead. What counts as worth keeping here is what the dataset's own notes cite: short statements a language model wrote about each speaker, each naming the turn it came from. The [results](research/salience/RESULTS.md) are from conversations the classifier did not see.

- **It ranks turns better than the hand-written score**, by a margin that is established at the regularisation it was fitted with. With much stronger regularisation it is behind, and with much weaker the margin is borderline.
- **It is not shown to rank better than how long a turn is, or worse.** A classifier that is given only the number of words gets about the same. The vector does carry something the length does not, and a classifier on both ranks best.
- **At the share of turns the app's gate lets through, none of the classifiers is shown to let more of the turns worth keeping through.**
- **Nor when fewer turns are let through**, which was looked at after the first results. There the hand-written score needs an order among the turns it scores the same. With the longer turn first, which needs no fitting, no classifier is shown to beat it, and the classifier on the vector alone does worse.
- **So the hand-written score stays in the app.**
- The labels are another extractor's choices on another kind of text. Measuring the gate against the app's own extractor needs a model to extract from several thousand turns ([#32](../../issues/32)).

### What is hand-set, and will be measured

The scoring weights, the salience gate that decides whether a message is worth extracting from, and the forgetting curve are documented baselines, not tuned results. The similarity cut-offs are fitted on a small hand-written set with no held-out split. Stages 2 and 3 exist to measure them, and to replace them where something measurably better is found. So far nothing measured is a reason to change the gate at the share of messages it lets through, and the ranking weights have not held up.

## Privacy

|                                 | Where it goes                                                                                                                                                                                                                                                                                                                                                                                                                           |
| ------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Your memories and conversations | Nowhere. They are stored in your browser.                                                                                                                                                                                                                                                                                                                                                                                               |
| Each message you send           | Nothing is sent until the browser has an access pass. After that, to a model provider, with your first name, the few memories chosen for it and the recent turns, to write the reply. Most messages that mention you (I, me, my) and are not a plain question are sent once more, with up to eight stored memories that look related, to extract what to remember. This project stores none of it.                                      |
| The access form                 | Your email address, how you heard of PrivatMemo and what you want to test, stored by this project in a database in the EU, with the last day the pass was used and how many replies and memory extractions it was served that day. Kept for a year (365 days), or deleted earlier with "Delete my answers" or by erasing everything; Cloudflare keeps a restore history of the database for 7 days. Nobody is contacted at the address. |
| An account                      | There is none, and no password.                                                                                                                                                                                                                                                                                                                                                                                                         |

PrivatMemo does not claim that nothing leaves your device: in the standard mode each message does. The page is served with a Content-Security-Policy that only allows connections to its own origin, and fonts are bundled, so the browser itself blocks any other destination. The full description is in [PRIVACY.md](PRIVACY.md).

## Run it locally

Requires Node 22.13 or later (CI uses 24) and pnpm.

```bash
pnpm install
pnpm fetch-model    # optional: the sentence model for recall by meaning (22 MiB, verified)
pnpm dev            # web app on http://localhost:5173, API on http://localhost:8787
```

It works with no keys, no Cloudflare account and without the sentence model: replies are scripted, memories are found by matching words, and the rest of the memory system runs for real. The access form works too: `pnpm dev` keeps its answers in a local copy of the database, under `apps/api/.wrangler/`. There are two ways to get replies written by a model, both after filling the form:

- **Workers AI.** Sign in with `pnpm --filter @privatmemo/api exec wrangler login`, then start the API with `pnpm --filter @privatmemo/api run dev:ai` and the web app with `pnpm --filter @privatmemo/web dev`. Workers AI has no local version, so this uses the real service and the account's free daily allowance.
- **Groq or OpenRouter.** Copy `apps/api/.dev.vars.example` to `apps/api/.dev.vars` and add a key and a model id.

```bash
pnpm check          # lint, typecheck, tests with coverage, build
pnpm fetch-benchmark-data && pnpm benchmark   # rerun the retrieval benchmark (about four minutes)
pnpm research   # export the benchmark's scores, then fit and evaluate the ranker and the classifier (needs uv, about six minutes)
pnpm e2e            # browser tests against the built app (see e2e/README.md)
```

## Deploy

The whole app is one Cloudflare Worker on the free plan.

```bash
pnpm fetch-model
pnpm build
pnpm --filter @privatmemo/api run deploy
```

The deploy also applies the database migrations. The D1 database is named by its id in `apps/api/wrangler.jsonc`; a copy deployed to another account creates its own first ([how](apps/api/README.md#deploying)).

A deployment needs nothing else to answer with a model. The Worker reaches Cloudflare Workers AI through a binding, so there is no key to create or store. On the Workers Free plan the daily allowance has no paid use beyond it, so it cannot cost anything; on a paid plan, use beyond the allowance is billed. With the configured model the allowance came to roughly 240 to 310 messages a day in the cases that were measured ([what they were](apps/api/README.md#the-free-allowance-of-workers-ai)). The model is `WORKERS_AI_MODEL` in `apps/api/wrangler.jsonc`. Leaving it empty turns Workers AI off, and replies are then scripted.

Groq and OpenRouter are optional. Groq is tried before Workers AI and OpenRouter after it. Each needs its model id in `wrangler.jsonc` (`GROQ_MODEL` is empty by default) and its key stored as a secret:

```bash
pnpm --filter @privatmemo/api exec wrangler secret put GROQ_API_KEY
```

After that, a push to `main` deploys automatically once CI has passed, provided the repository has the `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` secrets. The token needs the Workers Scripts Edit and D1 Edit permissions. Without them the deploy job reports that it is not configured and stops.

## Repository layout

| Path                             | What it is                                                                                             |
| -------------------------------- | ------------------------------------------------------------------------------------------------------ |
| [`packages/core`](packages/core) | The memory engine. Pure TypeScript, no DOM, no network.                                                |
| [`apps/api`](apps/api)           | The Cloudflare Worker: model proxy with fallback, extraction endpoint, daily quota, access passes.     |
| [`e2e`](e2e)                     | Browser tests against the built app, served by the Worker.                                             |
| [`research`](research)           | Python: models trained on the benchmark's data, with their evaluation.                                 |
| [`apps/web`](apps/web)           | The web app: landing page, companions, chat with the Memory Inspector, memory page, export and import. |

## How it is developed

Every change goes through an issue, a branch, a pull request, CI (lint, typecheck, tests with coverage, build) and a review before it is merged. The [closed pull requests](../../pulls?q=is%3Apr+is%3Aclosed) show the review findings and the commits that fixed them. Details are in [CONTRIBUTING.md](CONTRIBUTING.md).

## Prior art, and how this differs

- **[a16z-infra/companion-app](https://github.com/a16z-infra/companion-app)** is the tutorial that popularised the "companion with memory" genre. Its memory is a similarity search over a character's fixed backstory plus the last lines of the chat. PrivatMemo remembers things about the _user_, formed over time, and shows them.
- **mem0, Zep and Letta** are memory layers for developers building agents. PrivatMemo is an end-user app in which the memory is visible and editable by the person it is about, and it stores that memory on their device.
- **LoCoMo** is a public dataset of long conversations with questions about them. The retrieval benchmark and the learned ranker here use it, and their results are in this repository. **LongMemEval** is another such benchmark; it is not used here yet.

Nothing here is presented as a new idea in itself. What this repository contributes is the combination: memory the user can inspect and take away, a design that costs nothing to run, and a commitment to measure it.

## Author

Built by Belhassen Ouerghi, founder of Kertus AI, the company behind [PrivatRAG](https://kertus.ai/privatrag).

## Licence

The code is under the [MIT licence](LICENSE).

The files in [`research/ranker`](research/ranker) and [`research/salience`](research/salience) are different. The weights and results there are derived from LoCoMo, which is licensed CC BY-NC 4.0: they are offered for non-commercial use only, and the MIT licence does not cover them.
