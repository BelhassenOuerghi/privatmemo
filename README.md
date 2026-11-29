# PrivatMemo

**AI companions whose memory stays with you.**

PrivatMemo is a chat app with persistent companions (a mentor, a language partner, an interview coach, or one you define). What makes it different is how it treats memory:

- **You can see it.** Every reply shows which memories it used and how each one scored.
- **You own it.** The memory lives in your browser. You can correct it, delete it, and download all of it as one file.
- **It is measured.** The repository will ship a benchmark that compares this memory with simpler approaches, and reports the results either way.

It is a free, non-commercial project and runs entirely on free tiers.

## Status

The project is built in stages, and this file only claims what is merged.

| Stage             | What it delivers                                                         | Status      |
| ----------------- | ------------------------------------------------------------------------ | ----------- |
| 1. Live demo      | Memory engine, edge API, web app, deployment                             | In progress |
| 2. Benchmark      | Reproducible comparison against simpler memory approaches                | Planned     |
| 3. Trained models | A "worth remembering" classifier and a recall ranker, run in the browser | Planned     |
| 4. Extras         | Memory map, consolidation, a fully on-device private mode                | Planned     |

Right now the repository contains the tooling and the continuous-integration pipeline. Features arrive one pull request at a time; see the [pull requests](../../pulls?q=is%3Apr) for the history.

## Development

```bash
pnpm install
pnpm check      # lint, typecheck, tests with coverage, build
```

How changes are made, reviewed and merged is described in [CONTRIBUTING.md](CONTRIBUTING.md).

## Author

Built by Belhassen Ouerghi, founder of Kertus AI, the company behind [PrivatRAG](https://kertus.ai/privatrag).

## Licence

[MIT](LICENSE)
