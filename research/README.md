# PrivatMemo research

Models trained for PrivatMemo, with their training code and their evaluation. Python, kept apart from the TypeScript app.

## What is here

| Path | What it is |
| --- | --- |
| [`ranker/RESULTS.md`](ranker/RESULTS.md) | A ranker that learns how much to trust word matching, the sentence model and recency, evaluated on conversations it has not seen, and compared with simply adding the scores. Start here. |
| [`ranker/MODEL_CARD.md`](ranker/MODEL_CARD.md) | What that ranker is for, what it was fitted on, and what it must not be used for |
| `ranker/results.json`, `ranker/weights.json` | Every number in the report, and the fitted weights |
| `src/ranker/` | The code: loading the features, the metrics, the baselines, the ranker, the evaluation and the report |
| `tests/` | Tests on a small made-up benchmark, plus three that run on the real features when they are present |

## Run it

The ranker is trained on the scores the benchmark computes, so those are exported first, by the same TypeScript code and the same model the benchmark uses. They are exported twice, once for each way the benchmark presents a turn: with the name of its speaker in front, and as bare text.

```bash
pnpm fetch-model && pnpm fetch-benchmark-data   # once
pnpm research:ranker                            # export the features, fit, evaluate, write the report
pnpm research:check                             # lint, tests, and recompute the committed results
```

Needs [uv](https://docs.astral.sh/uv/), which installs the pinned Python and the dependencies by itself. The export takes about five minutes, the rest about one.

## Rules this code keeps

- **Held out means a whole conversation.** A test records the rows that reach the solver and the rows each fitted ranker then scores, and checks that they never share a conversation.
- **The ranker's settings are not chosen on a result.** They are constants in the code, fixed before the first run. Other settings are run afterwards and reported as such.
- **A choice made on the data is said to be one.** The benchmark put the speaker's name in front of each turn after seeing its first results. The evaluation is therefore repeated on the bare text, and both are in the report.
- **A learned model is compared with the same thing without the learning.** Here that is the two scores standardised and added.
- **Conversations are the units.** Intervals come from how the conversations differ, not from the number of questions.
- **Several seeds, and checks.** One check can only come out at chance, and does; the others show what the procedure does when there is nothing to learn or nothing to hold out. The report says what each can and cannot show.
- **One metric, two implementations.** The baselines are recomputed here from the exported scores, and a test checks that they equal the TypeScript benchmark's own results in every table, for both presentations.
- **Results are reported as they come out**, including what does not carry over to the app.

## Reproducing the committed results

`pnpm research:check` recomputes everything and compares it with what is committed in `ranker/`:

- every number must agree with `results.json` to within half a percentage point (0.02 for a weight). Byte-for-byte equality is not asked for, because the arithmetic underneath differs slightly from one machine to another. The command prints the largest difference it found;
- `RESULTS.md` and `weights.json` must be exactly what `results.json` gives, so neither can be edited by hand.

The report calls a difference established only when its interval is clear of zero by more than that half point, and borderline when it is not. A check that passes therefore cannot have changed anything the report says in words. CI runs the same check.

## Licence

The code in this folder is under the repository's MIT licence. The files in `ranker/` are different: the weights and results there are derived from LoCoMo, which is licensed CC BY-NC 4.0. They are offered for non-commercial use only, and the MIT licence does not cover them.
