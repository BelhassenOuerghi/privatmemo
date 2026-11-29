"""Runs the whole evaluation and turns it into numbers (`results.json`) and prose (`RESULTS.md`)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .data import Features
from .evaluate import CUTS, SEEDS, TRICK_CATEGORY, fit_on_everything, held_out
from .metrics import Interval, all_in_top, cluster_interval, paired_difference, worst_rank_of_evidence
from .rankers import INPUTS, LearnedRanker, baselines

LEARNED = "Learned ranker"
BASELINE = "BM25"
HAND_SET_NAME = "Sentence model, with recency (hand-set weights)"
HEADLINE_CUT = 10
APP_CUT = 4
KINDS = {1: "Several turns needed", 2: "About time", 3: "Needs outside knowledge", 4: "One turn is enough"}


def _interval(interval: Interval) -> dict[str, float]:
    return {"mean": interval.mean, "low": interval.low, "high": interval.high}


def compute(features: Features) -> dict[str, Any]:
    """Every number the report shows, as plain data."""
    answerable = features.categories != TRICK_CATEGORY
    groups = features.conversations[answerable]

    # Per question and cut: was all the evidence in the top k? For the learned ranker this is
    # the share of seeds in which it was, from rankers that never saw the question's conversation.
    learned = held_out(features)
    answered: dict[str, dict[int, np.ndarray]] = {LEARNED: {k: learned.answered(k) for k in CUTS}}
    for name, scores in baselines(features).items():
        worst = worst_rank_of_evidence(scores, features.labels, features.starts, features.counts)
        answered[name] = {k: all_in_top(worst, k) for k in CUTS}

    methods = {
        name: {str(k): _interval(cluster_interval(by_cut[k][answerable], groups)) for k in CUTS}
        for name, by_cut in answered.items()
    }
    against = {
        reference: {
            name: {
                str(k): _interval(
                    paired_difference(by_cut[k][answerable], answered[reference][k][answerable], groups)
                )
                for k in CUTS
            }
            for name, by_cut in answered.items()
            if name != reference
        }
        for reference in (BASELINE, HAND_SET_NAME)
    }

    # Only the kinds that occur: an empty group has no share to report.
    kinds = {kind: label for kind, label in KINDS.items() if (features.categories == kind).any()}
    by_kind = {
        name: {
            label: float(by_cut[HEADLINE_CUT][features.categories == kind].mean())
            for kind, label in kinds.items()
        }
        for name, by_cut in answered.items()
    }

    per_seed = [
        float((learned.worst_ranks[index] <= HEADLINE_CUT)[answerable].mean()) for index in range(len(SEEDS))
    ]
    weights = learned.weights.reshape(-1, len(INPUTS))

    ablations = {}
    for dropped in INPUTS:
        rest = tuple(name for name in INPUTS if name != dropped)
        without = held_out(features, inputs=rest).answered(HEADLINE_CUT)
        ablations[dropped] = {
            "answered": float(without[answerable].mean()),
            "difference": _interval(
                paired_difference(without[answerable], answered[LEARNED][HEADLINE_CUT][answerable], groups)
            ),
        }

    shuffled = held_out(features, shuffled_labels=True)
    noisy = held_out(features, noise=True)
    shuffled_weights = shuffled.weights.reshape(-1, len(INPUTS))
    controls = {
        "shuffled_labels": {
            "mean_weight": dict(zip(INPUTS, shuffled_weights.mean(axis=0).tolist(), strict=True)),
            "largest_weight": float(np.abs(shuffled_weights).max()),
            # In how many of the fits each weight has the sign it has with the real labels.
            "same_sign_as_real": dict(
                zip(
                    INPUTS,
                    (np.sign(shuffled_weights) == np.sign(weights.mean(axis=0))).mean(axis=0).tolist(),
                    strict=True,
                )
            ),
            "answered": float(shuffled.answered(HEADLINE_CUT)[answerable].mean()),
        },
        "noise_input": {
            "noise_weight_mean": float(noisy.weights[..., -1].mean()),
            "noise_weight_largest": float(np.abs(noisy.weights[..., -1]).max()),
            "answered": float(noisy.answered(HEADLINE_CUT)[answerable].mean()),
        },
    }

    defaults = LearnedRanker()
    return {
        "dataset": {
            "revision": features.revision,
            "conversations": len(np.unique(features.conversations)),
            "questions": len(features),
            "answerable": int(answerable.sum()),
            "rows": len(features.values),
        },
        "setup": {
            "inputs": list(INPUTS),
            "cuts": list(CUTS),
            "seeds": list(SEEDS),
            "negatives_per_question": defaults.negatives_per_question,
            "regularisation": defaults.regularisation,
        },
        "methods": methods,
        "against": against,
        "by_kind": by_kind,
        "seeds": per_seed,
        "weights": {
            "held_out_mean": dict(zip(INPUTS, weights.mean(axis=0).tolist(), strict=True)),
            "held_out_low": dict(zip(INPUTS, weights.min(axis=0).tolist(), strict=True)),
            "held_out_high": dict(zip(INPUTS, weights.max(axis=0).tolist(), strict=True)),
            "all_conversations": dict(zip(INPUTS, fit_on_everything(features).tolist(), strict=True)),
        },
        "ablations": ablations,
        "controls": controls,
    }


# ------------------------------------------------------------------------------------- prose


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _points(value: float) -> str:
    return f"{value * 100:+.1f}"


def _with_interval(entry: dict[str, float]) -> str:
    return f"{_pct(entry['mean'])} ({_pct(max(0.0, entry['low']))} to {_pct(min(1.0, entry['high']))})"


def _signed(entry: dict[str, float]) -> str:
    return f"{_points(entry['mean'])} ({_points(entry['low'])} to {_points(entry['high'])})"


def _verdict(entry: dict[str, float]) -> str:
    return "better" if entry["low"] > 0 else "worse" if entry["high"] < 0 else "no"


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


INPUT_NAMES = {
    "bm25": "BM25 score",
    "model": "Sentence model similarity",
    "hashing": "Word hashing similarity",
    "recency": "Recency (the app's own term)",
}


def render(results: dict[str, Any]) -> str:
    """The report, from the numbers. The same numbers always give the same text."""
    data, setup = results["dataset"], results["setup"]
    methods, against = results["methods"], results["against"]
    cuts = [str(k) for k in setup["cuts"]]
    head_cut, app_cut = str(HEADLINE_CUT), str(APP_CUT)
    order = sorted(methods, key=lambda name: -methods[name][head_cut]["mean"])
    learned_vs_bm25 = against[BASELINE][LEARNED]
    learned_vs_hand = against[HAND_SET_NAME][LEARNED]
    weights, controls = results["weights"], results["controls"]
    established = [k for k in cuts if _verdict(learned_vs_bm25[k]) == "better"]
    undecided = [k for k in cuts if _verdict(learned_vs_bm25[k]) == "no"]
    recency_drop = results["ablations"]["recency"]

    blocks = [
        "# A learned ranker: results",
        "<!-- Generated by `pnpm research:ranker`. Edit the code in research/src/ranker, not this file. -->",
        "The benchmark showed that plain word matching finds more than the sentence model on a public dataset, and that the app's hand-set recency term costs a great deal there. This asks the next question: if the weights are learned from data instead of set by hand, what do they come out as, and does the result beat the best single method on conversations it has not seen?",
        "## Read this first",
        "\n".join(
            [
                "- **This is a ranker for raw conversation turns**, trained and tested on LoCoMo, the dataset of the retrieval benchmark. It is not in the app. The app ranks short statements extracted from messages, with an importance each, and none of that is in this data.",
                f"- **Held out means a whole conversation.** There are {data['conversations']} conversations. Each is scored by a ranker fitted on the others, so no question is ever scored by a ranker that saw its conversation.",
                "- **Nothing was tuned on the test data.** The ranker is a logistic regression with default settings, fixed before the first run. The cuts, the seeds and the folds are constants in the code.",
                f"- **Ten conversations are few.** The intervals are 95% intervals that take the conversations as the units (Student's t with {data['conversations'] - 1} degrees of freedom), as in the benchmark.",
                "- The dataset is licensed CC BY-NC 4.0. Weights fitted on it are for non-commercial use, like this project.",
            ]
        ),
        "## Setup",
        _table(
            ["", ""],
            [
                [
                    "Data",
                    f"The scores the benchmark computes for every question and turn of LoCoMo (revision `{data['revision'][:12]}`): {data['rows']:,} rows for {data['questions']} questions, {data['answerable']} of them answerable. Written by `pnpm benchmark:features`, with the same code and model as the benchmark.",
                ],
                [
                    "Inputs",
                    "For each turn: its BM25 score, its similarity by the sentence model and by word hashing, and the app's recency term. The first three are standardised within the question, which uses no label.",
                ],
                [
                    "Ranker",
                    f"Logistic regression: does this turn hold the answer? All turns that do, and {setup['negatives_per_question']} sampled turns that do not, per question. L2 regularisation at scikit-learn's default (C = {setup['regularisation']:g}).",
                ],
                [
                    "Evaluation",
                    f"Leave one conversation out. Repeated with {len(setup['seeds'])} seeds for the sampling; a question's result is the share of seeds in which all its evidence was in the top k.",
                ],
                [
                    "Compared with",
                    "The methods of the benchmark, recomputed here from the same scores. A test checks that they match the benchmark's own results.",
                ],
            ],
        ),
        f"## Results on the {data['answerable']} answerable questions",
        f"A question counts as answered at k when all the turns that hold its answer are among the top k. The app itself takes the top {APP_CUT}.",
        _table(
            ["Method", *[f"k = {k}" for k in cuts]],
            [[name, *[_pct(methods[name][k]["mean"]) for k in cuts]] for name in order],
        ),
        f"With intervals, at the top {APP_CUT} and the top {HEADLINE_CUT}:",
        _table(
            ["Method", f"k = {APP_CUT}", f"k = {HEADLINE_CUT}"],
            [
                [name, _with_interval(methods[name][app_cut]), _with_interval(methods[name][head_cut])]
                for name in order
            ],
        ),
        f"## The learned ranker against {BASELINE}, and against the hand-set weights",
        "Differences in percentage points on the same questions. The difference is taken question by question before the interval is computed. A difference whose interval includes zero is not established.",
        _table(
            ["Learned ranker against", *[f"k = {k}" for k in cuts]],
            [
                [BASELINE, *[_signed(learned_vs_bm25[k]) for k in cuts]],
                ["The app's hand-set weights", *[_signed(learned_vs_hand[k]) for k in cuts]],
            ],
        ),
        "## What the weights came out as",
        "One weight per input. The three similarity scores are on the same footing (standardised within the question), so their weights can be compared with each other; recency runs from 0 to 1.",
        _table(
            ["Input", "Weight, held-out fits (lowest to highest)", "Weight, fitted on all conversations"],
            [
                [
                    INPUT_NAMES[name],
                    f"{weights['held_out_mean'][name]:+.2f} ({weights['held_out_low'][name]:+.2f} to {weights['held_out_high'][name]:+.2f})",
                    f"{weights['all_conversations'][name]:+.2f}",
                ]
                for name in setup["inputs"]
            ],
        ),
        f"The range is over all {data['conversations'] * len(setup['seeds'])} held-out fits ({data['conversations']} folds, {len(setup['seeds'])} seeds). The last column is what one would use; it is not evaluated on anything, and the held-out results above are the estimate of how it does.",
        "## What each input contributes",
        f"The ranker fitted again without one input, held out the same way. The difference is to the full ranker, at the top {HEADLINE_CUT}.",
        _table(
            ["Left out", f"Answered at k = {HEADLINE_CUT}", "Difference to the full ranker"],
            [
                [INPUT_NAMES[name], _pct(entry["answered"]), _signed(entry["difference"])]
                for name, entry in results["ablations"].items()
            ],
        ),
        "## Checks",
        "\n".join(
            [
                f"- **Labels moved to random turns.** Each training question keeps its number of evidence turns, placed at random. A ranker has nothing to learn from that. Averaged over the fits its weights are {', '.join(f'{value:+.3f}' for value in controls['shuffled_labels']['mean_weight'].values())}, in the order of the table above, against {', '.join(f'{value:+.2f}' for value in weights['held_out_mean'].values())} with the real labels. In a single fit a weight reaches {controls['shuffled_labels']['largest_weight']:.2f} at most, and its sign is the real one in {', '.join(f'{value:.0%}' for value in controls['shuffled_labels']['same_sign_as_real'].values())} of the fits, which is what chance gives; with the real labels every weight has the same sign in every fit. The share of questions answered is not the thing to look at here: weights this small still rank by some direction, and when that direction happens to agree with the scores the ranking is a fair one, so the figure ({_pct(controls['shuffled_labels']['answered'])}) is neither chance nor evidence of anything.",
                f"- **An input of pure noise.** Added as a fifth input, it gets a weight of {controls['noise_input']['noise_weight_mean']:+.3f} on average (at most {controls['noise_input']['noise_weight_largest']:.3f} in size in any fit), and the result at the top {HEADLINE_CUT} is {_pct(controls['noise_input']['answered'])}, against {_pct(methods[LEARNED][head_cut]['mean'])} without it.",
                f"- **The seed.** At the top {HEADLINE_CUT}, the five seeds give {', '.join(_pct(value) for value in results['seeds'])}. The sampling of negatives hardly matters.",
            ]
        ),
        "## By kind of question",
        f"All evidence in the top {HEADLINE_CUT}. No intervals: the smallest group has fewer than a hundred questions.",
        _table(
            ["Method", *results["by_kind"][order[0]]],
            [[name, *[_pct(value) for value in results["by_kind"][name].values()]] for name in order],
        ),
        "## What this shows, and what it does not",
        "\n".join(
            [
                f"- **A learned combination beats the best single method on conversations it has not seen.** At the top {HEADLINE_CUT} it answers {_pct(methods[LEARNED][head_cut]['mean'])} against {_pct(methods[BASELINE][head_cut]['mean'])} for {BASELINE}: {_signed(learned_vs_bm25[head_cut])} percentage points. At the top {APP_CUT} that the app takes: {_signed(learned_vs_bm25[app_cut])}. The gain is established at k = {', '.join(established) if established else 'no cut'}"
                + (f", and not at k = {', '.join(undecided)}" if undecided else "")
                + ".",
                "- **It needs both word matching and the sentence model.** Taking either away costs far more than taking away anything else. Fusing the two by rank, without learning, did not beat BM25 in the benchmark; weighting their scores does.",
                f"- **The data gives recency no positive weight.** Its weight is {weights['held_out_mean']['recency']:+.2f}, and leaving it out changes the result by {_signed(recency_drop['difference'])} points. In this dataset an answer is as likely to be in an old turn as in a recent one. The app's formula gives recency a fifth of the score, which is why the hand-set weights do so badly here: the learned ranker is {_signed(learned_vs_hand[head_cut])} points ahead of them at the top {HEADLINE_CUT}.",
                '- **Word hashing gets a negative weight although it is useful on its own.** It measures much the same thing as BM25, and next to BM25 the ranker uses it as a correction. Its sign should not be read as "hashing hurts".',
                "- **What it does not show:** that these weights are right for the app. The app's memories are short extracted statements, not turns; they carry an importance, which this data does not have; and whether recent things matter more to a person talking to a companion is not something a dataset of two people chatting can settle. Wiring a learned ranker into the app needs data of the app's own kind, which needs the part of the benchmark that extracts memories with a model.",
            ]
        ),
    ]
    return "\n\n".join(blocks) + "\n"
