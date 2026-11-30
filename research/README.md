# PrivatMemo research

Models trained for PrivatMemo, with their training code and their evaluation. Python, kept apart from the TypeScript app.

## What is here

| Path | What it is |
| --- | --- |
| [`ranker/RESULTS.md`](ranker/RESULTS.md) | A ranker that learns how much to trust word matching, the sentence model and recency, evaluated on conversations it has not seen, and compared with simply adding the scores. Start here. |
| [`ranker/MODEL_CARD.md`](ranker/MODEL_CARD.md) | What that ranker is for, what it was fitted on, and what it must not be used for |
| `ranker/results.json`, `ranker/weights.json` | Every number in the report, and the fitted weights |
| `src/ranker/` | The code: loading the features, the metrics, the baselines, the ranker, the evaluation and the report |
| [`salience/RESULTS.md`](salience/RESULTS.md) | A classifier for whether a message is worth remembering, measured against the hand-written score that gates the app's extractor. It ranks turns better than that score. As a gate it is not shown to be better, at the share of messages the score lets through or at lower ones. The report says both. |
| [`salience/MODEL_CARD.md`](salience/MODEL_CARD.md) | What that classifier is, what it was fitted on, and why it is not in the app |
| `salience/results.json`, `salience/weights.json` | Every number in that report, and the fitted classifier |
| `src/salience/` | The code: loading the turns, the classifiers, the evaluation and the report |
| `src/common/` | What both reports share: the interval of a mean, the wording of a verdict, and the check of recomputed results |
| `tests/` | Tests on small made-up data, plus four that run on the real features when they are present |

## Run it

Both models are trained on what the benchmark computes, so that is exported first, by the same TypeScript code and the same model the benchmark and the app use. For the ranker, the scores of every turn for every question, once for each way the benchmark presents a turn: with the name of its speaker in front, and as bare text. For the classifier, one row per turn with its vectors, the app's own hand-written score, and whether the dataset cites the turn.

```bash
pnpm fetch-model && pnpm fetch-benchmark-data   # once
pnpm research                                   # export the features, then fit, evaluate and write both reports
pnpm research:check                             # lint, tests, and recompute the committed results
```

Needs [uv](https://docs.astral.sh/uv/), which installs the pinned Python and the dependencies by itself. The export takes about five minutes, the rest about one.

## Rules this code keeps

- **Held out means a whole conversation.** A test records the rows that reach the solver and the rows each fitted ranker then scores, and checks that they never share a conversation.
- **The ranker's settings are not chosen on a result.** They are constants in the code, fixed before the first run. Other settings are run afterwards and reported as such.
- **A choice made on the data is said to be one.** The benchmark put the speaker's name in front of each turn after seeing its first results. The evaluation is therefore repeated on the bare text, and both are in the report.
- **A learned model is compared with the same thing without the learning.** For the ranker that is the two scores standardised and added. For the classifier it is the app's hand-written score, and a classifier that sees only how long a text is.
- **Conversations are the units.** Intervals come from how the conversations differ, not from the number of questions.
- **Several seeds, and checks.** One check can only come out at chance, and does; the others show what the procedure does when there is nothing to learn or nothing to hold out. The report says what each can and cannot show.
- **One metric, two implementations.** The baselines are recomputed here from the exported scores, and tests check that they equal every figure the TypeScript benchmark publishes for them: every cut with the speaker's name, and the top 10 on bare text. The rank fusion is also tested against a port of the benchmark's function on scores full of ties.
- **Sentences follow the numbers.** Every sentence of the report that states a direction is chosen from the numbers. Tests render the report on other numbers and check that it does not claim what they do not show.
- **Results are reported as they come out**, including what does not carry over to the app.

## Reproducing the committed results

`pnpm research:check` recomputes everything and compares it with what is committed in `ranker/` and in `salience/`:

- every number must agree with `results.json` to within a tenth of a percentage point (0.001 for a weight). Byte-for-byte equality is not asked for, because the arithmetic underneath may differ slightly from one machine to another. The command prints the largest difference it found; between macOS and Linux it has been zero to six decimals;
- the report rendered from the recomputed numbers must read the same as the committed one once the numbers are taken out: the same verdicts, the same conclusions, the same order of rows. Numbers that agree can still fall on two sides of a line the report draws, and then this fails;
- `RESULTS.md` and `weights.json` must be exactly what `results.json` gives, so neither can be edited by hand.

The report calls a difference established when its interval is clear of zero by more than half a point, and borderline when the interval ends within half a point of zero. CI runs the same check.

## Licence

The code in this folder is under the repository's MIT licence. The files in `ranker/` and `salience/` are different: the weights and results there are derived from LoCoMo, which is licensed CC BY-NC 4.0. They are offered for non-commercial use only, and the MIT licence does not cover them.
