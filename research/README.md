# PrivatMemo research

Models trained for PrivatMemo, with their training code and their evaluation. Python, kept apart from the TypeScript app.

## What is here

| Path | What it is |
| --- | --- |
| [`ranker/RESULTS.md`](ranker/RESULTS.md) | A ranker that learns how much to trust word matching, the sentence model and recency, evaluated on conversations it has not seen. Start here. |
| [`ranker/MODEL_CARD.md`](ranker/MODEL_CARD.md) | What that ranker is for, what it was fitted on, and what it must not be used for |
| `ranker/results.json`, `ranker/weights.json` | Every number in the report, and the fitted weights |
| `src/ranker/` | The code: loading the features, the metrics, the baselines, the ranker, the evaluation and the report |
| `tests/` | Tests on a small made-up benchmark, plus two that run on the real features when they are present |

## Run it

The ranker is trained on the scores the benchmark computes, so those are exported first, by the same TypeScript code and the same model the benchmark uses.

```bash
pnpm fetch-model && pnpm fetch-benchmark-data   # once
pnpm research:ranker                            # export the features, fit, evaluate, write the report
pnpm research:check                             # lint, tests, and recompute the committed results
```

Needs [uv](https://docs.astral.sh/uv/), which installs the pinned Python and the dependencies by itself.

## Rules this code keeps

- **The evaluation is fixed before any model is looked at.** The folds are the conversations, and the cuts, the seeds and the ranker's settings are constants in the code. Nothing is chosen on the scores a model gets.
- **Held out means a whole conversation.** A test checks that no fit ever sees the conversation it is then scored on.
- **Conversations are the units.** Intervals come from how the conversations differ, not from the number of questions.
- **Several seeds, and checks that should come out empty.** Labels moved to random turns, and an input of pure noise, are run every time and reported.
- **One metric, two implementations.** The baselines are recomputed here from the exported scores, and a test checks that they equal the TypeScript benchmark's own results.
- **Results are reported as they come out**, including what does not carry over to the app.

## Reproducing the committed results

`pnpm research:check` recomputes everything and compares it with `ranker/results.json`. The numbers must agree to within half a percentage point (0.02 for a weight). Byte-for-byte equality is not asked for, because the linear algebra underneath differs slightly from one machine to another; a real change is far larger than the tolerance. CI runs the same check.
