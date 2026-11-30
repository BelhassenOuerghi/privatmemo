"""Runs the whole evaluation and turns it into numbers (`results.json`) and prose (`RESULTS.md`).

As in the ranker's report, every sentence that states a direction is chosen from the numbers.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from common.intervals import mean_interval
from common.prose import EDGE, IN_A_CELL, IN_WORDS, bullets, pct, points, table, verdict

from .classify import CANDIDATE, HAND_WRITTEN, INPUTS, LENGTH, MODEL_AND_LENGTH, Classifier, design
from .data import Turns
from .evaluate import (
    SEEDS,
    TIE_DRAWS,
    auroc,
    average_precision,
    fitted_on_everything,
    held_out,
    pass_rate,
    precision,
    recall,
    recall_at_the_same_number,
    shuffle_within_conversations,
    with_ties_ordered_by,
)

#: Settings tried after the fact, on the candidate: the regularisation, and whether the inputs are standardised.
OTHER_SETTINGS = ((0.01, False), (0.1, False), (10.0, False), (100.0, False), (1.0, True))
#: Shares of turns passed at which the gates are compared, besides the share the app's gate passes.
OTHER_SHARES = (0.2, 0.3, 0.4, 0.5)
LICENCE = (
    "Non-commercial use only. Derived from LoCoMo, which is licensed CC BY-NC 4.0. "
    "The MIT licence of this repository's code does not cover this file."
)


def _interval(values: np.ndarray) -> dict[str, float]:
    interval = mean_interval(np.asarray(values, dtype=np.float64))
    return {"mean": interval.mean, "low": interval.low, "high": interval.high}


def compute(turns: Turns) -> dict[str, Any]:
    """Every number the report shows, as plain data. Each interval is over the conversations."""
    runs = {name: held_out(turns, parts, shares=OTHER_SHARES) for name, parts in INPUTS.items()}
    scores = {HAND_WRITTEN: turns.salience, **{name: run.scores for name, run in runs.items()}}
    area = {name: auroc(turns, values) for name, values in scores.items()}
    precise = {name: average_precision(turns, values) for name, values in scores.items()}

    gate_recall, gate_passes = recall(turns, turns.gate), pass_rate(turns, turns.gate)
    at_cost = {
        name: {
            "passes": _interval(pass_rate(turns, run.passes)),
            "recall": _interval(recall(turns, run.passes)),
            "precision": _interval(precision(turns, run.passes)),
            "recall_against_the_gate": _interval(recall(turns, run.passes) - gate_recall),
            "passes_against_the_gate": _interval(pass_rate(turns, run.passes) - gate_passes),
        }
        for name, run in runs.items()
    }

    # Added after the first results: the same comparison at other shares of turns passed. The
    # hand-written score has few values, so few shares it can be set to. At any other it is
    # measured at the number of turns the classifier passes in each conversation, and needs an
    # order among the turns it scores the same. Two are tried: a random one, which is the least
    # it could do, and the longer turn first, which needs no fitting either.
    by_length = with_ties_ordered_by(turns.salience, turns.words)
    settings_of_the_score = [
        {
            "at_least": float(value),
            "passes": float(pass_rate(turns, turns.salience >= value).mean()),
            "recall": float(recall(turns, turns.salience >= value).mean()),
        }
        for value in np.unique(turns.salience)[::-1]
    ]
    at_other_costs = {}
    for name, run in runs.items():
        at_other_costs[name] = {}
        for share in OTHER_SHARES:
            passes = run.passes_at[share]
            mine = recall(turns, passes)
            at_random = recall_at_the_same_number(turns, turns.salience, passes)
            longer_first = recall_at_the_same_number(turns, by_length, passes)
            at_other_costs[name][f"{share:g}"] = {
                "passes": _interval(pass_rate(turns, passes)),
                "recall": _interval(mine),
                "hand_written_at_random": _interval(at_random),
                "against_at_random": _interval(mine - at_random),
                "hand_written_by_length": _interval(longer_first),
                "against_by_length": _interval(mine - longer_first),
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

    sensitivity = []
    for regularisation, standardise in OTHER_SETTINGS:
        other = auroc(
            turns,
            held_out(
                turns, parts, settings=Classifier(regularisation=regularisation, standardise=standardise)
            ).scores,
        )
        sensitivity.append(
            {
                "regularisation": regularisation,
                "standardised": standardise,
                "auroc": float(other.mean()),
                "against_the_hand_written_score": _interval(other - area[HAND_WRITTEN]),
            }
        )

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
            "tie_draws": TIE_DRAWS,
            "other_shares": list(OTHER_SHARES),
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
            "passes": _interval(gate_passes),
            "recall": _interval(gate_recall),
            "precision": _interval(precision(turns, turns.gate)),
        },
        "at_the_gates_cost": at_cost,
        "settings_of_the_hand_written_score": settings_of_the_score,
        "at_other_costs": at_other_costs,
        "controls": {
            "trained_on_moved_labels": {"auroc": _interval(trained_on_moved)},
            "scored_against_moved_labels": {"auroc": _interval(scored_against_moved)},
            "fitted_on_everything": {
                "auroc": _interval(seen),
                "difference": _interval(seen - area[CANDIDATE]),
            },
        },
        "sensitivity": sensitivity,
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
        "input": "The vector the app's sentence model gives for the text: all-MiniLM-L6-v2 in its 8-bit quantised export, mean pooled and normalised (embedder id all-MiniLM-L6-v2-q8-mean).",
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


def _points_interval(entry: dict[str, float]) -> str:
    return f"{points(entry['mean'])} ({points(entry['low'])} to {points(entry['high'])})"


def _points_judged(entry: dict[str, float]) -> str:
    return f"{points(entry['mean'])} ({points(entry['low'])} to {points(entry['high'])}, {IN_WORDS[verdict(entry)]})"


def render(results: dict[str, Any]) -> str:
    """The report, from the numbers. The same numbers always give the same text."""
    data, setup = results["dataset"], results["setup"]
    methods, against = results["methods"], results["against"]
    gate, at_cost, controls = results["gate"], results["at_the_gates_cost"], results["controls"]
    elsewhere, steps = results["at_other_costs"], results["settings_of_the_hand_written_score"]
    candidate = setup["candidate"]
    conversations = data["conversations"]
    order = sorted(methods, key=lambda name: -methods[name]["auroc"]["mean"])
    learned = [name for name in order if name != HAND_WRITTEN]
    shares = [f"{share:g}" for share in setup["other_shares"]]

    def of_turns(share: str) -> str:
        return f"{float(share):.0%}"

    def setting(entry: dict[str, Any]) -> str:
        return f"C = {entry['regularisation']:g}" + (", inputs standardised" if entry["standardised"] else "")

    # ---- sentences that depend on how the numbers came out

    vs_hand, vs_length = against[HAND_WRITTEN][candidate]["auroc"], against[LENGTH][candidate]["auroc"]
    hand_vs_length = against[LENGTH][HAND_WRITTEN]["auroc"]
    at_gate = at_cost[candidate]["recall_against_the_gate"]
    areas = f"The area under the curve is {_area(methods[candidate]['auroc']['mean'])} against {_area(methods[HAND_WRITTEN]['auroc']['mean'])}: {_delta_judged(vs_hand)}."

    ranks = {
        "ahead": "**The classifier on the sentence vector ranks turns better than the app's hand-written score.**",
        "behind": "**The classifier on the sentence vector ranks turns worse than the app's hand-written score.**",
        "level": "**The classifier on the sentence vector is not shown to rank turns better than the app's hand-written score, or worse.**",
        "edge": "**Whether the classifier on the sentence vector ranks turns better than the app's hand-written score is borderline.**",
    }[verdict(vs_hand)] + f" {areas}"
    otherwise = [
        f"with {setting(entry)} it is {IN_A_CELL[verdict(entry['against_the_hand_written_score'])].replace('no', 'not established')}"
        for entry in results["sensitivity"]
        if verdict(entry["against_the_hand_written_score"]) != verdict(vs_hand)
    ]
    ranks += (
        f" That depends on the setting: {', '.join(otherwise)}."
        if otherwise
        else " It comes out the same way at every other setting tried."
    )

    length = {
        "ahead": "**It ranks better than the length of a turn alone.**",
        "behind": "**The length of a turn alone ranks better.**",
        "level": "**It is not shown to rank better than the length of a turn alone, or worse.**",
        "edge": "**Whether it ranks better than the length of a turn alone is borderline.**",
    }[verdict(vs_length)]
    length += f" Against a classifier that is given only the number of words, it is {_delta_judged(vs_length)}. The length alone gets {_area(methods[LENGTH]['auroc']['mean'])}, and against it the hand-written score is {_delta_judged(hand_vs_length)}."
    with_length = against[LENGTH].get(MODEL_AND_LENGTH, {}).get("auroc")
    if with_length is not None:
        length += (
            f" The vector does carry something the length does not: with the length added, it is {_delta_judged(with_length)} against the length alone."
            if verdict(with_length) == "ahead"
            else f" With the length added, it is {_delta_judged(with_length)} against the length alone."
        )
    if data["words_cited"] > data["words_others"] and methods[LENGTH]["auroc"]["low"] > 0.5 + EDGE:
        length += f" Length says this much here because cited turns are longer: {data['words_cited']:.0f} words on average against {data['words_others']:.0f}."

    off_cost = at_cost[candidate]["passes_against_the_gate"]["mean"]
    where = "At the cost of the app's gate" if abs(off_cost) < 0.03 else "Near the cost of the app's gate"
    cost = {
        "ahead": f"**{where}, it lets more of the cited turns through.**",
        "behind": f"**{where}, it lets fewer of the cited turns through.**",
        "level": f"**{where}, it is not shown to let more of the cited turns through, or fewer.**",
        "edge": f"**{where}, whether it lets more of the cited turns through is borderline.**",
    }[verdict(at_gate)]
    cost += f" The gate passes {pct(gate['passes']['mean'])} of all turns and {pct(gate['recall']['mean'])} of the cited ones. With its threshold set to pass the same share on the conversations it was fitted on, the classifier passes {pct(at_cost[candidate]['passes']['mean'])} of the turns of a conversation it has not seen and {pct(at_cost[candidate]['recall']['mean'])} of the cited ones: {_points_judged(at_gate)} points."

    # The classifier that ranks best, when it is not the candidate.
    best = order[0]
    if best not in (candidate, HAND_WRITTEN):
        best_reading = (
            f"**The best at ranking is another one: {best[0].lower()}{best[1:]}.** Its area under the curve is {_area(methods[best]['auroc']['mean'])}: {_delta_judged(against[HAND_WRITTEN][best]['auroc'])} against the hand-written score"
            + (
                f" and {_delta_judged(against[LENGTH][best]['auroc'])} against the length alone"
                if best != LENGTH
                else ""
            )
            + f". As a gate at the app's cost it passes {pct(at_cost[best]['recall']['mean'])} of the cited turns, which against the app's gate is {_points_judged(at_cost[best]['recall_against_the_gate'])} points."
        )
    else:
        best_reading = ""

    # At other costs. Only shares clearly below the one the gate passes are "fewer turns". Just
    # below the gate's own setting is the hand-written score's next one, and between the two
    # every turn has the same score, so the order among them decides everything there.
    gate_share = gate["passes"]["mean"]
    lower_shares = [share for share in shares if float(share) < gate_share - 0.03]
    settings_below = [step["passes"] for step in steps if step["passes"] < gate_share - 1e-9]
    next_below = max(settings_below, default=0.0)

    def verdicts_below(name: str, opponent: str) -> list[str]:
        return [verdict(elsewhere[name][share][opponent]) for share in lower_shares]

    def at_each_share(name: str, opponent: str) -> str:
        return ", ".join(
            f"{_points_judged(elsewhere[name][share][opponent])} at {of_turns(share)}"
            for share in lower_shares
        )

    def cell(entry: dict[str, float]) -> str:
        return f"{_points_interval(entry)}, {IN_A_CELL[verdict(entry)]}"

    against_length = verdicts_below(candidate, "against_by_length")
    ahead, behind = against_length.count("ahead"), against_length.count("behind")
    if not lower_shares:
        cheaper = ""
    else:
        if ahead == len(lower_shares):
            cheaper = "**Set to pass fewer turns, it lets through more of the cited ones than the hand-written score, even with that score's ties ordered by length.**"
        elif ahead > 0:
            cheaper = "**Set to pass fewer turns, it is ahead of the hand-written score with its ties ordered by length at some shares and not at others.**"
        elif behind == len(lower_shares):
            cheaper = "**Set to pass fewer turns, it does worse than the hand-written score once that score's ties are ordered by length.**"
        elif behind > 0:
            cheaper = "**Set to pass fewer turns, it does no better than the hand-written score once that score's ties are ordered by length, and worse at some shares.**"
        else:
            cheaper = "**Set to pass fewer turns, it is not shown to do better than the hand-written score once that score's ties are ordered by length.**"
        cheaper += f" This comparison was added after the first results, and its shares were picked then. The hand-written score has {len(steps)} values. Below the {pct(gate_share)} of turns its gate passes, its next setting passes {pct(next_below)}, and every turn in between has the same score, so what order they are put in decides everything there. With a random order, the candidate against it, in points of the cited turns passed, is {at_each_share(candidate, 'against_at_random')}. With the longer turn first, which needs no fitting, it is {at_each_share(candidate, 'against_by_length')}."
        if best_reading:
            cheaper += f" {best}: {at_each_share(best, 'against_at_random')} with a random order, and {at_each_share(best, 'against_by_length')} with the longer turn first."

    ahead_at_the_gate = [
        name for name, entry in at_cost.items() if verdict(entry["recall_against_the_gate"]) == "ahead"
    ]
    always_ahead_below = [
        name
        for name in learned
        if lower_shares and all(word == "ahead" for word in verdicts_below(name, "against_by_length"))
    ]
    sometimes_ahead_below = [name for name in learned if "ahead" in verdicts_below(name, "against_by_length")]

    def listed(names: list[str]) -> str:
        return "; ".join(f"{name[0].lower()}{name[1:]}" for name in names)

    if ahead_at_the_gate:
        outcome = f"**At the app's own cost, a learned classifier lets more of the cited turns through than the gate**: {listed(ahead_at_the_gate)}. Whether that holds for the app's own messages is the open question below."
    elif always_ahead_below:
        outcome = f"**So at the share of turns the gate passes today, nothing here is a reason to replace it. To pass fewer, a learned score is the way.** At today's share none of the learned classifiers is shown to let more of the cited turns through. At every lower share tried, these are ahead of the hand-written score even with its ties ordered by length: {listed(always_ahead_below)}."
    elif sometimes_ahead_below:
        outcome = f"**So at the share of turns the gate passes today, nothing here is a reason to replace it, and below it the picture is mixed.** At today's share none of the learned classifiers is shown to let more of the cited turns through. Against the hand-written score with its ties ordered by length, these are ahead at some lower shares and not at others: {listed(sometimes_ahead_below)}."
    elif lower_shares:
        outcome = "**So nothing here is a reason to replace the app's gate.** At the share of turns it passes today, none of the learned classifiers is shown to let more of the cited turns through. To pass fewer, the hand-written score needs an order among the turns it scores the same, and the length of the turn gives one that no classifier here is shown to beat."
    else:
        outcome = "**So nothing here is a reason to replace the app's gate**: at the share of turns it passes, none of the learned classifiers is shown to let more of the cited turns through."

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
                f"**What was fixed before the first run, and what was not.** The classifiers, what each of them sees, the regularisation (scikit-learn's default, C = {setup['regularisation']:g}), which of them is the candidate for the app, and the comparison at the cost of the app's gate were fixed before the first run. Two things were added after it and are marked where they appear: other settings of the candidate, and the comparison at other shares of turns passed.",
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
                    f"Every turn of LoCoMo (revision `{data['revision'][:12]}`), as bare text, with a shared picture as its caption: {data['turns']:,} turns in {conversations} conversations. For each, the app's own score and gate, the number of words, and the vectors of the app's sentence model (all-MiniLM-L6-v2 in its 8-bit quantised export) and of its hashing embedder. Written by `pnpm benchmark:features`, with the app's own code.",
                ],
                ["Label", "Whether one of the dataset's observations cites the turn."],
                [
                    "Classifiers",
                    "The app's hand-written score, as it is. And four logistic regressions: on the number of words alone (its logarithm), on the hashing vector, on the sentence vector, and on the sentence vector with the number of words. The one on the sentence vector alone is the candidate: the app computes that vector for every message anyway. The inputs are used as they are, not standardised.",
                ],
                [
                    "Ranking",
                    f"The area under the ROC curve: the chance that a cited turn is scored above one that is not; 0.5 is a coin, and two turns with the same score count as half. And the average precision, for which a score that knows nothing gets the share of cited turns; turns with the same score are put in a random order, averaged over {setup['tie_draws']} orders. The hand-written score has few values, so many ties.",
                ],
                [
                    "As a gate",
                    "The app's gate passes a certain share of turns. Each learned classifier gets the threshold that passes the same share on the conversations it was fitted on, and is then measured on the one left out. The share it passes there is close to the gate's and not equal to it, so both are shown.",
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
                        f"{_points_interval(at_cost[name]['recall_against_the_gate'])}, {IN_A_CELL[verdict(at_cost[name]['recall_against_the_gate'])]}",
                    ]
                    for name in learned
                ],
            ],
        ),
        "## As a gate, at other costs",
        f"Added after the first results, with shares picked then: the comparison above is at one share of turns only. The hand-written score has {len(steps)} values. Used as a gate at each of them, it passes:",
        table(
            ["Score at least", *[f"{step['at_least']:g}" for step in steps]],
            [
                ["Of all turns, passes", *[pct(step["passes"]) for step in steps]],
                ["Of the cited turns, passes", *[pct(step["recall"]) for step in steps]],
            ],
        ),
        "It cannot be set to a share in between. To compare with it there all the same, each learned classifier gets the threshold that passes a given share of turns on the conversations it was fitted on. What it then passes on the conversation left out, of all turns and of the cited ones:",
        table(
            ["Classifier", *[f"Asked for {of_turns(share)}" for share in shares]],
            [
                [
                    name,
                    *[
                        f"{pct(elsewhere[name][share]['passes']['mean'])} of turns, {pct(elsewhere[name][share]['recall']['mean'])} of the cited"
                        for share in shares
                    ],
                ]
                for name in learned
            ],
        ),
        "The hand-written score is measured at the same number of turns in each conversation left out. Where that number falls among turns it scores the same, it needs an order among them, and two are tried. First a random order, which is the least it could do. Cited turns passed, in points, the classifier against it:",
        table(
            ["Classifier", *[f"Asked for {of_turns(share)}" for share in shares]],
            [
                [name, *[cell(elsewhere[name][share]["against_at_random"]) for share in shares]]
                for name in learned
            ],
        ),
        "Then the longer turn first, by the number of words. That needs no fitting either:",
        table(
            ["Classifier", *[f"Asked for {of_turns(share)}" for share in shares]],
            [
                [name, *[cell(elsewhere[name][share]["against_by_length"]) for share in shares]]
                for name in learned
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
        "The regularisation was fixed before the first run. These were run afterwards, on the candidate, to show how much the result depends on it. None was used to choose anything. A sentence vector has length 1, so each of its coordinates is small, and a given C holds its weights back more than it would the weight of a larger input. The last row puts every input on the same footing first, with the mean and spread of the conversations fitted on.",
        table(
            ["Setting", "Area under the ROC curve", "Against the app's hand-written score", "Established?"],
            [
                [
                    f"C = {setup['regularisation']:g} (as reported)",
                    _area(methods[candidate]["auroc"]["mean"]),
                    _delta(vs_hand),
                    IN_A_CELL[verdict(vs_hand)],
                ],
                *[
                    [
                        setting(entry),
                        _area(entry["auroc"]),
                        _delta(entry["against_the_hand_written_score"]),
                        IN_A_CELL[verdict(entry["against_the_hand_written_score"])],
                    ]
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
                *([cheaper] if cheaper else []),
                outcome,
                "**What it does not show:** which gate is the better one for the app. The labels are another extractor's choices on another kind of text. The app's extractor keeps what a person says about themselves to a companion; the dataset's observations were written about both sides of a chat between two characters, and cite a large share of all turns. Whether the result carries over needs messages of the app's own kind, labelled by the app's own extractor, which needs a model provider. Until then the hand-written score stays in the app.",
            ]
        ),
    ]
    return "\n\n".join(blocks) + "\n"
