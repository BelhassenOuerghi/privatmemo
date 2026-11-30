"""Runs the whole evaluation and turns it into numbers (`results.json`) and prose (`RESULTS.md`).

As in the ranker's report, every sentence that states a direction is chosen from the numbers.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from common.intervals import mean_interval
from common.prose import IN_A_CELL, IN_WORDS, bullets, pct, points, table, verdict

from .classify import CANDIDATE, HAND_WRITTEN, INPUTS, LENGTH, Classifier, design
from .data import Turns
from .evaluate import (
    SEEDS,
    auroc,
    average_precision,
    fitted_on_everything,
    held_out,
    pass_rate,
    precision,
    recall,
    shuffle_within_conversations,
)

#: Other strengths of regularisation, run after the fact to show how much the result depends on it.
OTHER_SETTINGS = (0.1, 10.0)
LICENCE = (
    "Non-commercial use only. Derived from LoCoMo, which is licensed CC BY-NC 4.0. "
    "The MIT licence of this repository's code does not cover this file."
)


def _interval(values: np.ndarray) -> dict[str, float]:
    interval = mean_interval(np.asarray(values, dtype=np.float64))
    return {"mean": interval.mean, "low": interval.low, "high": interval.high}


def compute(turns: Turns) -> dict[str, Any]:
    """Every number the report shows, as plain data. Each interval is over the conversations."""
    runs = {name: held_out(turns, parts) for name, parts in INPUTS.items()}
    scores = {HAND_WRITTEN: turns.salience, **{name: run.scores for name, run in runs.items()}}
    area = {name: auroc(turns, values) for name, values in scores.items()}
    precise = {name: average_precision(turns, values) for name, values in scores.items()}

    gate_recall = recall(turns, turns.gate)
    at_cost = {
        name: {
            "passes": _interval(pass_rate(turns, run.passes)),
            "recall": _interval(recall(turns, run.passes)),
            "precision": _interval(precision(turns, run.passes)),
            "recall_against_the_gate": _interval(recall(turns, run.passes) - gate_recall),
        }
        for name, run in runs.items()
    }

    # Checks, all on the candidate. Fitted on labels moved to random turns it should rank no
    # better than a coin; so should the real scores against moved labels; and fitted on
    # everything shows how much it gains from having seen a conversation.
    parts = INPUTS[CANDIDATE]
    moved = [shuffle_within_conversations(turns, np.random.default_rng([seed, 10_000])) for seed in SEEDS]
    trained_on_moved = np.mean(
        [
            auroc(
                turns,
                held_out(
                    turns,
                    parts,
                    training_labels=lambda fold, seed=seed: shuffle_within_conversations(
                        turns, np.random.default_rng([seed, fold])
                    ),
                ).scores,
            )
            for seed in SEEDS
        ],
        axis=0,
    )
    scored_against_moved = np.mean([auroc(turns, scores[CANDIDATE], labels) for labels in moved], axis=0)
    final, threshold = fitted_on_everything(turns, parts)
    seen = auroc(turns, final.score(design(turns, parts)))

    cited, others = turns.labels, ~turns.labels
    return {
        "licence": LICENCE,
        "dataset": {
            "revision": turns.revision,
            "conversations": len(np.unique(turns.conversations)),
            "turns": len(turns),
            "cited": float(cited.mean()),
            "words_cited": float(turns.words[cited].mean()),
            "words_others": float(turns.words[others].mean()),
        },
        "setup": {
            "regularisation": Classifier().regularisation,
            "candidate": CANDIDATE,
            "inputs": {name: list(parts) for name, parts in INPUTS.items()},
            "seeds": list(SEEDS),
        },
        "methods": {
            name: {"auroc": _interval(area[name]), "average_precision": _interval(precise[name])}
            for name in scores
        },
        "against": {
            reference: {
                name: {
                    "auroc": _interval(area[name] - area[reference]),
                    "average_precision": _interval(precise[name] - precise[reference]),
                }
                for name in scores
                if name != reference
            }
            for reference in (HAND_WRITTEN, LENGTH)
        },
        "gate": {
            "passes": _interval(pass_rate(turns, turns.gate)),
            "recall": _interval(gate_recall),
            "precision": _interval(precision(turns, turns.gate)),
        },
        "at_the_gates_cost": at_cost,
        "controls": {
            "trained_on_moved_labels": {"auroc": _interval(trained_on_moved)},
            "scored_against_moved_labels": {"auroc": _interval(scored_against_moved)},
            "fitted_on_everything": {
                "auroc": _interval(seen),
                "difference": _interval(seen - area[CANDIDATE]),
            },
        },
        "sensitivity": [
            {
                "regularisation": value,
                "auroc": float(
                    auroc(
                        turns, held_out(turns, parts, settings=Classifier(regularisation=value)).scores
                    ).mean()
                ),
            }
            for value in OTHER_SETTINGS
        ],
        "candidate": {
            "inputs": list(parts),
            "weights": final.weights.tolist(),
            "intercept": final.intercept,
            "threshold": threshold,
        },
    }


def weights_file(results: dict[str, Any]) -> dict[str, Any]:
    """The fitted classifier as a file of its own, with what it is and is not for."""
    candidate = results["candidate"]
    return {
        "about": "A linear classifier on a sentence vector: is something in this text worth remembering? Fitted on LoCoMo. A research result: it is not used by the app. See RESULTS.md and MODEL_CARD.md.",
        "licence": results["licence"],
        "input": "The vector the sentence model (all-MiniLM-L6-v2, mean pooled, normalised) gives for the text.",
        "score": "The dot product of the vector and the weights, plus the intercept. A text passes when its score is at least the threshold.",
        "intercept": candidate["intercept"],
        "threshold": candidate["threshold"],
        "weights": candidate["weights"],
    }


# ------------------------------------------------------------------------------------- prose


def _area(value: float) -> str:
    return f"{value:.3f}"


def _area_with_interval(entry: dict[str, float]) -> str:
    return f"{_area(entry['mean'])} ({_area(entry['low'])} to {_area(entry['high'])})"


def _delta(entry: dict[str, float]) -> str:
    return f"{entry['mean']:+.3f} ({entry['low']:+.3f} to {entry['high']:+.3f})"


def _delta_judged(entry: dict[str, float]) -> str:
    return f"{entry['mean']:+.3f} ({entry['low']:+.3f} to {entry['high']:+.3f}, {IN_WORDS[verdict(entry)]})"


def _share(entry: dict[str, float]) -> str:
    return f"{pct(entry['mean'])} ({pct(max(0.0, entry['low']))} to {pct(min(1.0, entry['high']))})"


def _points_judged(entry: dict[str, float]) -> str:
    return f"{points(entry['mean'])} ({points(entry['low'])} to {points(entry['high'])}, {IN_WORDS[verdict(entry)]})"


def render(results: dict[str, Any]) -> str:
    """The report, from the numbers. The same numbers always give the same text."""
    data, setup = results["dataset"], results["setup"]
    methods, against = results["methods"], results["against"]
    gate, at_cost, controls = results["gate"], results["at_the_gates_cost"], results["controls"]
    candidate = setup["candidate"]
    conversations = data["conversations"]
    order = sorted(methods, key=lambda name: -methods[name]["auroc"]["mean"])
    learned = [name for name in order if name != HAND_WRITTEN]

    # ---- sentences that depend on how the numbers came out

    longer = data["words_cited"] > data["words_others"]
    vs_hand, vs_length = against[HAND_WRITTEN][candidate]["auroc"], against[LENGTH][candidate]["auroc"]
    hand_vs_length = against[LENGTH][HAND_WRITTEN]["auroc"]
    at_gate = at_cost[candidate]["recall_against_the_gate"]

    ranks = {
        "ahead": f"**The classifier on the sentence vector ranks turns better than the app's hand-written score.** The area under the curve is {_area(methods[candidate]['auroc']['mean'])} against {_area(methods[HAND_WRITTEN]['auroc']['mean'])}: {_delta_judged(vs_hand)}.",
        "behind": f"**The classifier on the sentence vector ranks turns worse than the app's hand-written score.** The area under the curve is {_area(methods[candidate]['auroc']['mean'])} against {_area(methods[HAND_WRITTEN]['auroc']['mean'])}: {_delta_judged(vs_hand)}.",
        "level": f"**The classifier on the sentence vector is not shown to rank turns better than the app's hand-written score, or worse.** The area under the curve is {_area(methods[candidate]['auroc']['mean'])} against {_area(methods[HAND_WRITTEN]['auroc']['mean'])}: {_delta_judged(vs_hand)}.",
        "edge": f"**Whether the classifier on the sentence vector ranks turns better than the app's hand-written score is borderline.** The area under the curve is {_area(methods[candidate]['auroc']['mean'])} against {_area(methods[HAND_WRITTEN]['auroc']['mean'])}: {_delta_judged(vs_hand)}.",
    }[verdict(vs_hand)]

    length = {
        "ahead": f"**It sees more than the length of a turn.** Against a classifier that is given only the number of words, it is {_delta_judged(vs_length)}.",
        "behind": f"**The length of a turn alone does better.** Against a classifier that is given only the number of words, it is {_delta_judged(vs_length)}.",
        "level": f"**It is not shown to see more than the length of a turn.** Against a classifier that is given only the number of words, it is {_delta_judged(vs_length)}.",
        "edge": f"**Whether it sees more than the length of a turn is borderline.** Against a classifier that is given only the number of words, it is {_delta_judged(vs_length)}.",
    }[verdict(vs_length)]
    length += f" The length alone gets {_area(methods[LENGTH]['auroc']['mean'])}, and against it the hand-written score is {_delta_judged(hand_vs_length)}."
    if longer:
        length += f" Length carries a good deal here because cited turns are longer: {data['words_cited']:.0f} words on average against {data['words_others']:.0f}."

    cost = {
        "ahead": "**At the same cost as the app's gate, it lets more of the cited turns through.**",
        "behind": "**At the same cost as the app's gate, it lets fewer of the cited turns through.**",
        "level": "**At the same cost as the app's gate, it is not shown to let more of the cited turns through, or fewer.**",
        "edge": "**At the same cost as the app's gate, whether it lets more of the cited turns through is borderline.**",
    }[verdict(at_gate)]
    cost += f" The gate passes {pct(gate['passes']['mean'])} of all turns and {pct(gate['recall']['mean'])} of the cited ones. With its threshold set to pass the same share on the conversations it was fitted on, the classifier passes {pct(at_cost[candidate]['passes']['mean'])} of the turns of a conversation it has not seen and {pct(at_cost[candidate]['recall']['mean'])} of the cited ones: {_points_judged(at_gate)} points."

    # The classifier that ranks best, when it is not the candidate: what it is, and whether it is a better gate.
    best = order[0]
    if best not in (candidate, HAND_WRITTEN):
        best_gate = at_cost[best]["recall_against_the_gate"]
        best_reading = (
            f"**The best at ranking is another one: {best[0].lower()}{best[1:]}.** Its area under the curve is {_area(methods[best]['auroc']['mean'])}: {_delta_judged(against[HAND_WRITTEN][best]['auroc'])} against the hand-written score"
            + (
                f" and {_delta_judged(against[LENGTH][best]['auroc'])} against the length alone"
                if best != LENGTH
                else ""
            )
            + f". As a gate at the app's cost it passes {pct(at_cost[best]['recall']['mean'])} of the cited turns, which against the app's gate is {_points_judged(best_gate)} points."
        )
    else:
        best_reading = ""

    stays = verdict(at_gate) != "ahead" and all(
        verdict(entry["recall_against_the_gate"]) != "ahead" for entry in at_cost.values()
    )
    outcome = (
        "**So nothing here is a reason to replace the app's gate.** A learned score ranks the turns better over the whole range, but the gate works at one point of that range, and at that point none of the learned classifiers is shown to let more of the cited turns through."
        if stays
        else "**At the app's own cost, a learned classifier lets more of the cited turns through than the gate.** Whether that holds for the app's own messages is the open question below."
    )

    seen = controls["fitted_on_everything"]
    gap = seen["difference"]["mean"]
    if gap > 0.01:
        seen_reading = f" It does better on conversations it has seen, by {gap:.3f}: it has one weight per dimension of the vector, {len(results['candidate']['weights'])} in all, and that is enough to fit some of what is particular to a conversation. The held-out figure is the one to go by."
    else:
        seen_reading = " Having seen a conversation gains it next to nothing."

    def near_coin(entry: dict[str, float]) -> str:
        return (
            "no better than a coin"
            if entry["low"] <= 0.5 + 0.01 and entry["high"] >= 0.5 - 0.01
            else "not what a coin gives, which has to be explained before the results can be trusted"
        )

    blocks = [
        "# A classifier for what is worth remembering: results",
        "<!-- Generated by `pnpm research:salience`. Edit the code in research/src/salience, not this file. -->",
        "Before the app sends a message to the model that extracts memories, a hand-written score decides whether the message is worth sending. The model call is slow and counts against a daily quota, so the score is a gate. This asks whether a small classifier, on the sentence vector the app already computes for every message, would be a better gate.",
        "## Read this first",
        bullets(
            [
                f'**"Worth remembering" means here: cited by the dataset.** LoCoMo, the dataset of the retrieval benchmark, comes with short statements about each speaker, written by a language model session by session, and each statement names the turn it was taken from. A turn that is cited is one an extractor found something in. {pct(data["cited"])} of the {data["turns"]:,} turns are cited. It is not the app\'s own extractor, which needs a model provider to run; it stands in for one.',
                f"**Held out means a whole conversation.** There are {conversations} conversations. Each is scored by a classifier fitted on the others.",
                f"**Nothing was chosen on a result.** The classifiers, what each of them sees, the regularisation (scikit-learn's default, C = {setup['regularisation']:g}) and which of them is the candidate for the app were fixed before the first run. Other strengths of regularisation were run afterwards and are shown as such.",
                "**The length of a turn is a baseline of its own.** A classifier can look good by learning that long turns are cited more often. One classifier is given the number of words and nothing else, and every other is compared with it.",
                "**These are turns of two characters chatting**, written by language models and checked by people. Both speakers count. A message typed to a companion may read differently.",
                f"**There are only {conversations} conversations.** Every figure is the mean over the conversations, each counted once, with a 95% interval from how they differ (Student's t with {conversations - 1} degrees of freedom). A difference is taken conversation by conversation. It is called established when its interval is clear of zero by more than half a point (0.005 for an area under the curve), borderline when the interval ends within that of zero, and not established otherwise.",
                "**Non-commercial use only.** The dataset is licensed CC BY-NC 4.0. The weights and results in this folder are derived from it, and the MIT licence of the code does not cover them.",
            ]
        ),
        "## Setup",
        table(
            ["", ""],
            [
                [
                    "Data",
                    f"Every turn of LoCoMo (revision `{data['revision'][:12]}`), as bare text, with a shared picture as its caption: {data['turns']:,} turns in {conversations} conversations. For each, the app's own score and gate, the number of words, and the vectors of the sentence model and of the hashing embedder. Written by `pnpm benchmark:features`, with the app's own code.",
                ],
                ["Label", "Whether one of the dataset's observations cites the turn."],
                [
                    "Classifiers",
                    "The app's hand-written score, as it is. And four logistic regressions: on the number of words alone (its logarithm), on the hashing vector, on the sentence vector, and on the sentence vector with the number of words. The one on the sentence vector alone is the candidate: the app computes that vector for every message anyway.",
                ],
                [
                    "Ranking",
                    "The area under the ROC curve: the chance that a cited turn is scored above one that is not; 0.5 is a coin. And the average precision, for which a score that knows nothing gets the share of cited turns.",
                ],
                [
                    "As a gate",
                    "The app's gate passes a certain share of turns. Each learned classifier gets the threshold that passes the same share on the conversations it was fitted on, and is then measured on the one left out: what share it passes there, and how many of the cited turns are among them.",
                ],
            ],
        ),
        "## How well each ranks the turns",
        table(
            ["Classifier", "Area under the ROC curve", "Average precision"],
            [
                [
                    name,
                    _area_with_interval(methods[name]["auroc"]),
                    _area_with_interval(methods[name]["average_precision"]),
                ]
                for name in order
            ],
        ),
        f"A coin gets 0.500 and {_area(data['cited'])}.",
        "## The comparisons",
        "Differences in the area under the ROC curve, taken conversation by conversation.",
        table(
            [
                "Classifier",
                "Against the app's hand-written score",
                "Established?",
                "Against length only",
                "Established?",
            ],
            [
                [
                    name,
                    *(
                        [
                            _delta(against[HAND_WRITTEN][name]["auroc"]),
                            IN_A_CELL[verdict(against[HAND_WRITTEN][name]["auroc"])],
                        ]
                        if name != HAND_WRITTEN
                        else ["", ""]
                    ),
                    *(
                        [
                            _delta(against[LENGTH][name]["auroc"]),
                            IN_A_CELL[verdict(against[LENGTH][name]["auroc"])],
                        ]
                        if name != LENGTH
                        else ["", ""]
                    ),
                ]
                for name in order
            ],
        ),
        "## As a gate, at the cost of the app's gate",
        "Of all turns, the share that passes is what the gate costs: each one that passes is a call to the extractor. Of the cited turns, the share that passes is what the gate is for.",
        table(
            [
                "Classifier",
                "Of all turns, passes",
                "Of the cited turns, passes",
                "Of those that pass, cited",
                "Cited turns passed, against the app's gate",
            ],
            [
                [
                    "The app's gate",
                    _share(gate["passes"]),
                    _share(gate["recall"]),
                    _share(gate["precision"]),
                    "",
                ],
                *[
                    [
                        name,
                        _share(at_cost[name]["passes"]),
                        _share(at_cost[name]["recall"]),
                        _share(at_cost[name]["precision"]),
                        f"{points(at_cost[name]['recall_against_the_gate']['mean'])} ({points(at_cost[name]['recall_against_the_gate']['low'])} to {points(at_cost[name]['recall_against_the_gate']['high'])}), {IN_A_CELL[verdict(at_cost[name]['recall_against_the_gate'])]}",
                    ]
                    for name in learned
                ],
            ],
        ),
        "## Checks",
        f"All on the candidate, the classifier on the sentence vector. Area under the ROC curve; the shuffles are repeated with {len(setup['seeds'])} seeds and averaged.",
        bullets(
            [
                f"**Fitted on labels moved to random turns.** Each conversation keeps its number of cited turns, placed at random, with a shuffle of its own for every fit. Measured against the real labels on the conversation left out: {_area_with_interval(controls['trained_on_moved_labels']['auroc'])}, {near_coin(controls['trained_on_moved_labels']['auroc'])}.",
                f"**Scored against labels moved to random turns.** The real held-out scores against labels placed at random: {_area_with_interval(controls['scored_against_moved_labels']['auroc'])}, {near_coin(controls['scored_against_moved_labels']['auroc'])}. This checks the scoring, not the fitting.",
                f"**Fitted and scored on the same conversations.** {_area_with_interval(seen['auroc'])}, against {_area(methods[candidate]['auroc']['mean'])} held out: {_delta(seen['difference'])}."
                + seen_reading,
            ]
        ),
        "## Other settings",
        "The regularisation was fixed before the first run. These were run afterwards, on the candidate, to show how much the result depends on it. Neither was used to choose anything.",
        table(
            ["C", "Area under the ROC curve"],
            [
                [f"{setup['regularisation']:g} (as reported)", _area(methods[candidate]["auroc"]["mean"])],
                *[
                    [f"{entry['regularisation']:g}", _area(entry["auroc"])]
                    for entry in results["sensitivity"]
                ],
            ],
        ),
        "## What this shows, and what it does not",
        bullets(
            [
                ranks,
                length,
                cost,
                *([best_reading] if best_reading else []),
                outcome,
                "**What it does not show:** which gate is the better one for the app. The labels are another extractor's choices on another kind of text. The app's extractor keeps what a person says about themselves to a companion; the dataset's observations were written about both sides of a chat between two characters, and cite a large share of all turns. Whether the result carries over needs messages of the app's own kind, labelled by the app's own extractor, which needs a model provider. Until then the hand-written score stays in the app.",
            ]
        ),
    ]
    return "\n\n".join(blocks) + "\n"
