"""Runs the whole evaluation and turns it into numbers (`results.json`) and prose (`RESULTS.md`).

Every sentence of the report that states a direction ("ahead", "negative", "more often") is
chosen from the numbers, never written down. The same code run on other data must not print
a sentence its numbers contradict.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .data import TEXT_ONLY, WITH_SPEAKER, Features
from .evaluate import (
    CUTS,
    SEEDS,
    TRICK_CATEGORY,
    HeldOut,
    fit_on_each_conversation,
    fit_on_everything,
    held_out,
    in_sample,
    shuffle_labels_within_questions,
)
from .metrics import (
    Interval,
    all_in_top,
    chance_all_in_top,
    cluster_interval,
    jackknife_interval,
    mean_interval,
    paired_difference,
    worst_rank_of_evidence,
)
from .rankers import (
    APP_INPUTS,
    BM25,
    FUSION,
    HAND_SET_NAME,
    INPUTS,
    MODEL,
    SUM,
    LearnedRanker,
    baselines,
    design_matrix,
    within_question_z,
)

LEARNED = "Learned ranker"
HEADLINE_CUT = 10
APP_CUT = 4
KINDS = {1: "Several turns needed", 2: "About time", 3: "Needs outside knowledge", 4: "One turn is enough"}
#: Half a percentage point. With ten conversations an interval that ends this close to zero is
#: not called either way: the report says "borderline".
EDGE = 0.005
#: Other settings of the ranker, run after the fact to show how much the result depends on them.
OTHER_SETTINGS = ((5, 1.0), (100, 1.0), (20, 0.01), (20, 100.0))
OLD_DAYS = 90
#: Weights tried for recency, with the other three weights left as fitted.
RECENCY_WEIGHTS = (-1.0, -0.4, 0.0, 0.4, 1.0, 2.0, 4.0)
#: The range of recency weights over which the result is also swept finely, and the number of steps.
FLAT, FLAT_STEPS = 0.4, 40
LICENCE = (
    "Non-commercial use only. Derived from LoCoMo, which is licensed CC BY-NC 4.0. "
    "The MIT licence of this repository's code does not cover this file."
)

Answered = dict[str, dict[int, np.ndarray]]


def _interval(interval: Interval) -> dict[str, float]:
    return {"mean": interval.mean, "low": interval.low, "high": interval.high}


def _named(names: tuple[str, ...], values: np.ndarray) -> dict[str, float]:
    return dict(zip(names, np.asarray(values, dtype=np.float64).tolist(), strict=True))


def _one_presentation(features: Features) -> tuple[dict[str, Any], Answered, HeldOut]:
    """The comparison of methods and the fitted weights, for one way of presenting a turn."""
    answerable = features.categories != TRICK_CATEGORY
    groups = features.conversations[answerable]

    # Per question and cut: was all the evidence in the top k? For the learned ranker this is
    # the share of seeds in which it was, from rankers that never saw the question's conversation.
    learned = held_out(features, keep_scores=True)
    answered: Answered = {LEARNED: {k: learned.answered(k) for k in CUTS}}
    for name, scores in baselines(features).items():
        worst = worst_rank_of_evidence(scores, features.labels, features.starts, features.counts)
        answered[name] = {k: all_in_top(worst, k) for k in CUTS}

    def against(reference: str, names: list[str]) -> dict[str, Any]:
        return {
            name: {
                str(k): _interval(
                    paired_difference(
                        answered[name][k][answerable], answered[reference][k][answerable], groups
                    )
                )
                for k in CUTS
            }
            for name in names
        }

    everything = fit_on_everything(features)
    low, high = jackknife_interval(everything, learned.weights_by_fold())
    all_fits = learned.weights.reshape(-1, len(INPUTS))
    alone = fit_on_each_conversation(features)
    results = {
        "methods": {
            name: {str(k): _interval(cluster_interval(by_cut[k][answerable], groups)) for k in CUTS}
            for name, by_cut in answered.items()
        },
        "against": {
            BM25: against(BM25, [name for name in answered if name != BM25]),
            SUM: against(SUM, [LEARNED]),
            HAND_SET_NAME: against(HAND_SET_NAME, [LEARNED]),
        },
        "weights": {
            "all_conversations": _named(INPUTS, everything),
            "jackknife_low": _named(INPUTS, low),
            "jackknife_high": _named(INPUTS, high),
            # In what share of the held-out fits, and in how many of the fits on one conversation
            # alone, a weight has the sign it has when fitted on everything.
            "held_out_same_sign": _named(INPUTS, (np.sign(all_fits) == np.sign(everything)).mean(axis=0)),
            "single_conversation_same_sign": {
                name: int(count)
                for name, count in zip(
                    INPUTS, (np.sign(alone) == np.sign(everything)).sum(axis=0), strict=True
                )
            },
        },
    }
    return results, answered, learned


def compute(speaker: Features, text: Features) -> dict[str, Any]:
    """Every number the report shows, as plain data.

    `speaker` holds the scores of turns with the speaker's name in front, which is what the
    benchmark reports and what most of this is about. `text` holds the scores of the bare
    text, on which the main comparison is repeated.
    """
    features = speaker
    answerable = features.categories != TRICK_CATEGORY
    groups = features.conversations[answerable]
    main, answered, learned = _one_presentation(features)
    on_text, _, _ = _one_presentation(text)
    full = answered[LEARNED][HEADLINE_CUT]

    def share(values: np.ndarray) -> float:
        return float(values[answerable].mean())

    def difference(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        return _interval(paired_difference(a[answerable], b[answerable], groups))

    # The weights the app sets by hand, learned: the same ranker on the two inputs the app's
    # formula has for a raw turn.
    app = held_out(features, inputs=APP_INPUTS)
    app_inputs = {
        "answered": {
            str(k): _interval(cluster_interval(app.answered(k)[answerable], groups))
            for k in (APP_CUT, HEADLINE_CUT)
        },
        "against": {
            name: {str(k): difference(app.answered(k), answered[name][k]) for k in (APP_CUT, HEADLINE_CUT)}
            for name in (HAND_SET_NAME, MODEL, BM25)
        },
        "weights": _named(APP_INPUTS, fit_on_everything(features, inputs=APP_INPUTS)),
    }

    ablations = {}
    for dropped in INPUTS:
        rest = tuple(name for name in INPUTS if name != dropped)
        without = held_out(features, inputs=rest)
        ablations[dropped] = {
            "answered": share(without.answered(HEADLINE_CUT)),
            "difference": difference(without.answered(HEADLINE_CUT), full),
            "weights": _named(rest, without.weights.reshape(-1, len(rest)).mean(axis=0)),
        }

    # Checks. The first can only come out at chance; the others show what the procedure does
    # when there is nothing to learn, or nothing to hold out.
    assert learned.scores is not None
    evidence = np.add.reduceat(features.labels.astype(np.int64), features.starts)
    moved = [
        share(
            all_in_top(
                worst_rank_of_evidence(
                    scores,
                    # A stream of its own: the shuffles used for training are numbered by fold, from 0.
                    shuffle_labels_within_questions(features, np.random.default_rng([seed, 10_000])),
                    features.starts,
                    features.counts,
                ),
                HEADLINE_CUT,
            )
        )
        for seed, scores in zip(SEEDS, learned.scores, strict=True)
    ]
    shuffled = held_out(features, train_on_shuffled_labels=True, keep_scores=True)
    assert shuffled.scores is not None
    shuffled_weights = shuffled.weights.reshape(-1, len(INPUTS))
    everything = np.array(list(main["weights"]["all_conversations"].values()))
    per_fit = []
    for scores in shuffled.scores:
        worst = worst_rank_of_evidence(scores, features.labels, features.starts, features.counts)
        per_fit += [
            float((worst[answerable & (features.conversations == fold)] <= HEADLINE_CUT).mean())
            for fold in shuffled.folds
        ]
    noisy = held_out(features, noise=True)
    seen = (in_sample(features) <= HEADLINE_CUT).mean(axis=0)
    controls = {
        "scored_against_moved_labels": {
            "answered": float(np.mean(moved)),
            "chance": share(chance_all_in_top(evidence, features.counts, HEADLINE_CUT)),
        },
        "trained_on_moved_labels": {
            "fits": len(shuffled_weights),
            "mean_weight": _named(INPUTS, shuffled_weights.mean(axis=0)),
            "largest_weight": float(np.abs(shuffled_weights).max()),
            "same_sign_as_real": _named(
                INPUTS, (np.sign(shuffled_weights) == np.sign(everything)).mean(axis=0)
            ),
            "answered_lowest": float(np.min(per_fit)),
            "answered_median": float(np.median(per_fit)),
            "answered_highest": float(np.max(per_fit)),
        },
        "noise_input": {
            "noise_weight_mean": float(noisy.weights[..., -1].mean()),
            "noise_weight_largest": float(np.abs(noisy.weights[..., -1]).max()),
            "answered": share(noisy.answered(HEADLINE_CUT)),
        },
        "fitted_on_everything": {"answered": share(seen), "difference": difference(seen, full)},
    }

    defaults = LearnedRanker()
    sensitivity = []
    for negatives, regularisation in OTHER_SETTINGS:
        other = held_out(
            features, settings=LearnedRanker(negatives_per_question=negatives, regularisation=regularisation)
        )
        sensitivity.append(
            {
                "negatives_per_question": negatives,
                "regularisation": regularisation,
                "answered": {str(k): share(other.answered(k)) for k in (APP_CUT, HEADLINE_CUT)},
            }
        )

    # How much the result depends on the weight of recency: the other three weights stay as
    # fitted on all conversations, and recency's is set by hand. A few values for the table,
    # and a fine sweep of the range around zero for its lowest and highest result.
    matrix = design_matrix(features)

    def with_recency(value: float) -> float:
        tried = everything.copy()
        tried[INPUTS.index("recency")] = value
        worst = worst_rank_of_evidence(matrix @ tried, features.labels, features.starts, features.counts)
        return share(all_in_top(worst, HEADLINE_CUT))

    fine = [with_recency(-FLAT + 2 * FLAT * step / FLAT_STEPS) for step in range(FLAT_STEPS + 1)]

    # Are the turns that hold an answer older than the rest? Per conversation, the share of
    # evidence rows that are old minus the share of the other rows that are.
    rows = features.rows_of(answerable)
    old = features.column("age_days") > OLD_DAYS
    older = []
    for name in np.unique(features.conversations):
        mine = rows & features.rows_of(features.conversations == name)
        older.append(old[mine & features.labels].mean() - old[mine & ~features.labels].mean())

    kinds = {kind: label for kind, label in KINDS.items() if (features.categories == kind).any()}
    return {
        "licence": LICENCE,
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
        WITH_SPEAKER: main,
        TEXT_ONLY: on_text,
        "by_kind": {
            name: {
                label: float(by_cut[HEADLINE_CUT][features.categories == kind].mean())
                for kind, label in kinds.items()
            }
            for name, by_cut in answered.items()
        },
        "kind_sizes": {label: int((features.categories == kind).sum()) for kind, label in kinds.items()},
        "seeds": [
            share((learned.worst_ranks[index] <= HEADLINE_CUT).astype(np.float64))
            for index in range(len(SEEDS))
        ],
        "app_inputs": app_inputs,
        "ablations": ablations,
        "controls": controls,
        "sensitivity": sensitivity,
        "recency_sweep": [{"recency": value, "answered": with_recency(value)} for value in RECENCY_WEIGHTS],
        "recency_range": {
            "from": -FLAT,
            "to": FLAT,
            "step": 2 * FLAT / FLAT_STEPS,
            "lowest": float(min(fine)),
            "highest": float(max(fine)),
        },
        "evidence_age": {
            "days": OLD_DAYS,
            "evidence": float(old[rows & features.labels].mean()),
            "others": float(old[rows & ~features.labels].mean()),
            "difference": _interval(mean_interval(np.array(older))),
        },
        "hashing": {
            "correlation_with_bm25": float(
                np.corrcoef(
                    within_question_z(features.column("hashing"), features.starts, features.counts),
                    within_question_z(features.column("bm25"), features.starts, features.counts),
                )[0, 1]
            )
        },
    }


def weights_file(results: dict[str, Any]) -> dict[str, Any]:
    """The fitted weights as a file of their own, with what they are and are not for."""
    return {
        "about": "A linear ranker for raw conversation turns, fitted on LoCoMo. A research result: it is not used by the app. See RESULTS.md and MODEL_CARD.md.",
        "licence": results["licence"],
        "presentation": 'A turn is scored with the name of its speaker in front, as in "Ada: I joined a choir yesterday".',
        "inputs": results["setup"]["inputs"],
        "standardised_within_question": [name for name in results["setup"]["inputs"] if name != "recency"],
        "weights": results[WITH_SPEAKER]["weights"]["all_conversations"],
    }


# ------------------------------------------------------------------------------------- prose


def verdict(entry: dict[str, float]) -> str:
    """What the interval of a difference allows one to say: `ahead`, `behind`, `level` or `edge`."""
    if entry["low"] > EDGE:
        return "ahead"
    if entry["high"] < -EDGE:
        return "behind"
    if entry["low"] < -EDGE and entry["high"] > EDGE:
        return "level"
    return "edge"


IN_WORDS = {"ahead": "established", "behind": "established", "level": "not established", "edge": "borderline"}
IN_A_CELL = {"ahead": "ahead", "behind": "behind", "level": "no", "edge": "borderline"}


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _points(value: float) -> str:
    return f"{value * 100:+.1f}"


def _with_interval(entry: dict[str, float]) -> str:
    return f"{_pct(entry['mean'])} ({_pct(max(0.0, entry['low']))} to {_pct(min(1.0, entry['high']))})"


def _signed(entry: dict[str, float]) -> str:
    return f"{_points(entry['mean'])} ({_points(entry['low'])} to {_points(entry['high'])})"


def _judged(entry: dict[str, float]) -> str:
    return f"{_points(entry['mean'])} ({_points(entry['low'])} to {_points(entry['high'])}, {IN_WORDS[verdict(entry)]})"


def _weight(value: float) -> str:
    return f"{value:+.2f}"


def _sign(value: float) -> str:
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def _table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


INPUT_NAMES = {
    "bm25": "BM25 score",
    "model": "Sentence model similarity",
    "hashing": "Word hashing similarity",
    "recency": "Recency (the app's own term)",
}


def render(results: dict[str, Any]) -> str:
    """The report, from the numbers. The same numbers always give the same text."""
    data, setup = results["dataset"], results["setup"]
    main, bare = results[WITH_SPEAKER], results[TEXT_ONLY]
    methods, against = main["methods"], main["against"]
    cuts = [str(k) for k in setup["cuts"]]
    head, app = str(HEADLINE_CUT), str(APP_CUT)
    both = (app, head)
    order = sorted(methods, key=lambda name: -methods[name][head]["mean"])
    weights, controls, ablations = main["weights"], results["controls"], results["ablations"]
    own, age = results["app_inputs"], results["evidence_age"]
    conversations, fits = data["conversations"], data["conversations"] * len(setup["seeds"])
    sweep, flat = results["recency_sweep"], results["recency_range"]
    fitted = weights["all_conversations"]

    comparisons = [
        (f"Learned ranker against {BM25}", against[BM25][LEARNED]),
        (f"Scores added, no learning, against {BM25}", against[BM25][SUM]),
        ("Learned ranker against the scores added without learning", against[SUM][LEARNED]),
        ("Learned ranker against the app's hand-set weights", against[HAND_SET_NAME][LEARNED]),
    ]

    def presentations(name: str, reference: str | None = None) -> list[str]:
        """One row of the table that puts the two presentations side by side."""
        if reference is None:
            return [_pct(source["methods"][name][k]["mean"]) for source in (main, bare) for k in both]
        return [_signed(source["against"][reference][name][k]) for source in (main, bare) for k in both]

    def verdicts(source: dict[str, Any], reference: str, name: str) -> list[str]:
        """The verdicts at the app's cut and at the headline cut, in that order."""
        return [verdict(source["against"][reference][name][k]) for k in both]

    # ---- sentences that depend on how the numbers came out

    smaller_on_text = bare["against"][BM25][LEARNED][head]["mean"] < against[BM25][LEARNED][head]["mean"]

    sum_main, sum_bare = verdicts(main, BM25, SUM), verdicts(bare, BM25, SUM)
    if sum_main == ["ahead", "ahead"]:
        sum_heading = "**With the speaker's name, adding the two scores beats the best single method, and that takes no learning.**"
    else:
        sum_heading = "**Adding the two scores, with no learning, against the best single method, with the speaker's name.**"
    if sum_bare == ["ahead", "ahead"]:
        sum_on_text = "It holds on bare text as well"
    elif "ahead" in sum_bare:
        sum_on_text = "On bare text it holds at one of the two cuts only"
    else:
        sum_on_text = "It does not hold on bare text"

    learn_main, learn_bare = verdicts(main, SUM, LEARNED), verdicts(bare, SUM, LEARNED)
    if learn_main == ["level", "ahead"]:
        learn_heading = f"**With the speaker's name, learning the weights adds to that at the top {HEADLINE_CUT} and not at the top {APP_CUT}, the cut the app uses.**"
    elif learn_main == ["ahead", "ahead"]:
        learn_heading = "**With the speaker's name, learning the weights adds to that at both cuts.**"
    else:
        learn_heading = (
            "**What learning the weights adds on top of adding the scores, with the speaker's name.**"
        )
    # At the app's cut: which of the two does the work, the adding or the learning?
    adding_does_it = sum_main[0] == "ahead" and learn_main[0] != "ahead"
    learning_does_it = sum_bare[0] != "ahead" and learn_bare[0] == "ahead"
    which = (
        f" At the top {APP_CUT}, then, what gains over {BM25} is the adding when the speaker's name is there and the learning when it is not."
        if adding_does_it and learning_does_it
        else ""
    )
    same_way = all(
        verdicts(main, reference, name) == verdicts(bare, reference, name)
        for reference, name in ((BM25, LEARNED), (BM25, SUM), (SUM, LEARNED))
    )

    own_vs_model = [verdict(own["against"][MODEL][k]) for k in both]
    if "ahead" not in own_vs_model:
        own_heading = "**Learning the app's own two weights does no better than the sentence model alone.**"
    else:
        own_heading = "**The app's own two weights, learned.**"
    own_recency = own["weights"]["recency"]
    own_reading = (
        " The gain over the hand-set weights comes from no longer rewarding recent turns, which is what the benchmark measured as the cost of the recency term."
        if own_recency <= 0 and verdict(own["against"][HAND_SET_NAME][head]) == "ahead"
        else ""
    )
    gap = methods[LEARNED][head]["mean"] - own["answered"][head]["mean"]
    own_rest = (
        f" The remaining {_points(gap).lstrip('+')} points to the full ranker ({_pct(methods[LEARNED][head]['mean'])}) come with the inputs the formula does not have, above all word matching."
        if gap > 0
        and abs(ablations["bm25"]["difference"]["mean"]) >= abs(ablations["hashing"]["difference"]["mean"])
        else ""
    )

    recency = fitted["recency"]
    recency_clear = weights["jackknife_high"]["recency"] < 0 or weights["jackknife_low"]["recency"] > 0
    recency_matters_little = (
        max(abs(ablations["recency"]["difference"][end]) for end in ("low", "high")) < 0.01
        and flat["highest"] - flat["lowest"] < 0.01
    )
    if recency_clear and recency_matters_little:
        recency_heading = f"**Recency gets a {_sign(recency)} weight, and the result hardly depends on it.**"
    elif recency_matters_little:
        recency_heading = "**The result hardly depends on the weight of recency.**"
    else:
        recency_heading = "**Recency.**"
    extreme = sweep[-1]
    if extreme["answered"] < flat["lowest"] - 0.02:
        at_the_extreme = f"A large positive weight costs a great deal: {_pct(extreme['answered'])} at {_weight(extreme['recency'])}."
    else:
        at_the_extreme = f"At {_weight(extreme['recency'])} it is {_pct(extreme['answered'])}."
    age_claim = {
        "ahead": "Turns that hold an answer are more often old ones",
        "behind": "Turns that hold an answer are more often recent ones",
        "level": "Turns that hold an answer are not shown to be older than the rest, or more recent",
        "edge": "Whether turns that hold an answer are older than the rest is borderline",
    }[verdict(age["difference"])]

    without_bm25, without_model = (
        ablations["bm25"]["weights"]["hashing"],
        ablations["model"]["weights"]["hashing"],
    )
    if fitted["hashing"] < 0 < without_bm25:
        hashing_heading = "**Word hashing gets a negative weight next to BM25 and the sentence model, and a positive one without BM25.**"
        hashing_reading = (
            ' Next to both, the ranker uses it as a correction. The sign should not be read as "hashing hurts": leaving it out lowers the result.'
            if ablations["hashing"]["difference"]["mean"] < 0
            else " Next to both, the ranker uses it as a correction."
        )
    else:
        hashing_heading = "**The weight of word hashing.**"
        hashing_reading = ""

    moved_weights = controls["trained_on_moved_labels"]["mean_weight"]
    if max(abs(value) for value in moved_weights.values()) < 0.25 * min(
        abs(value) for value in fitted.values()
    ):
        moved_reading = " So the weights above are not something the procedure produces from any labels."
    else:
        moved_reading = (
            " These are not near zero, which has to be explained before the weights above can be trusted."
        )

    seen = controls["fitted_on_everything"]
    if max(abs(seen["difference"][end]) for end in ("mean", "low", "high")) < 0.01:
        seen_reading = " Having seen a conversation gains this ranker nothing: it has one weight per input and cannot memorise. It follows that no check on the scores could reveal a leak between conversations here. That no fit sees the conversation it then scores is a property of the code, and a test checks it on the rows that reach the solver."
    else:
        seen_reading = " Having seen a conversation changes the result, so a leak between conversations would show in the scores."

    spread = max(results["seeds"]) - min(results["seeds"])
    seed_reading = (
        " The sampling of negatives hardly matters."
        if spread < 0.005
        else f" The seeds differ by {_points(spread).lstrip('+')} points."
    )

    default_row = [
        f"{setup['negatives_per_question']} (as reported)",
        f"{setup['regularisation']:g} (as reported)",
        _pct(methods[LEARNED][app]["mean"]),
        _pct(methods[LEARNED][head]["mean"]),
    ]

    blocks = [
        "# A learned ranker: results",
        "<!-- Generated by `pnpm research:ranker`. Edit the code in research/src/ranker, not this file. -->",
        "The retrieval benchmark compares single methods and one way of combining two of them. This asks what comes next. If the weights the app sets by hand are learned from data instead, what do they come out as? Does a combination of the methods beat the best single one on conversations it has not seen? And how much of that is the learning?",
        "## Read this first",
        _bullets(
            [
                "**This is a ranker for raw conversation turns**, trained and tested on LoCoMo, the dataset of the retrieval benchmark. It is not in the app. The app ranks short statements extracted from messages, with an importance each, and none of that is in this data.",
                f"**Held out means a whole conversation.** There are {conversations} conversations. Each is scored by a ranker fitted on the others, so no question is ever scored by a ranker that saw its conversation.",
                "**One choice was made on this data, before this work, and it matters.** A turn is searched with the name of its speaker in front. The benchmark adopted that after seeing its first results. Most of what follows is reported for that presentation. The main comparison is repeated on the bare text in a section of its own"
                + (", where the gain is smaller" if smaller_on_text else "")
                + (", and the conclusions say which of them hold there." if not same_way else "."),
                f"**The ranker's settings were not chosen on a result.** It is a logistic regression with scikit-learn's default regularisation and {setup['negatives_per_question']} sampled negatives per question, both fixed before the first run. A section below shows other settings, run afterwards.",
                f"**There are only {conversations} conversations.** The intervals are 95% intervals that take the conversations as the units (Student's t with {conversations - 1} degrees of freedom), as in the benchmark. A difference is called established when its interval is clear of zero by more than half a point, borderline when the interval ends within half a point of zero, and not established otherwise.",
                "**Non-commercial use only.** The dataset is licensed CC BY-NC 4.0. The weights and results in this folder are derived from it, and the MIT licence of the code does not cover them.",
            ]
        ),
        "## Setup",
        _table(
            ["", ""],
            [
                [
                    "Data",
                    f"The scores the benchmark computes for every question and turn of LoCoMo (revision `{data['revision'][:12]}`): {data['rows']:,} rows for {data['questions']} questions, {data['answerable']} of them answerable. Written by `pnpm benchmark:features`, with the same code and model as the benchmark, once for each presentation of a turn.",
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
                    "The methods of the benchmark, recomputed here from the same scores, and one the benchmark does not have: the standardised scores of BM25 and the sentence model added with equal weights, with nothing fitted. Tests check the recomputed methods against every figure the benchmark publishes for them: all cuts with the speaker's name, and the top 10 on bare text.",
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
                [name, _with_interval(methods[name][app]), _with_interval(methods[name][head])]
                for name in order
            ],
        ),
        "## The comparisons",
        "Differences in percentage points on the same questions. The difference is taken question by question before the interval is computed.",
        _table(
            ["", *[f"k = {k}" for k in cuts]],
            [[label, *[_signed(entry[k]) for k in cuts]] for label, entry in comparisons],
        ),
        "Is the difference established?",
        _table(
            ["", *[f"k = {k}" for k in cuts]],
            [[label, *[IN_A_CELL[verdict(entry[k])] for k in cuts]] for label, entry in comparisons],
        ),
        "## The weights the app sets by hand, learned",
        "The app's formula has three terms: relevance by the sentence model, recency, and importance. Raw turns have no importance, so what can be learned here is the balance between the first two. This is the same ranker on those two inputs only, held out the same way.",
        _table(
            ["", f"k = {APP_CUT}", f"k = {HEADLINE_CUT}"],
            [
                [
                    "The app's formula, weights set by hand",
                    *[_with_interval(methods[HAND_SET_NAME][k]) for k in both],
                ],
                ["The same two inputs, weights learned", *[_with_interval(own["answered"][k]) for k in both]],
                ["Learned against hand-set", *[_signed(own["against"][HAND_SET_NAME][k]) for k in both]],
                [
                    "Learned against the sentence model alone",
                    *[_signed(own["against"][MODEL][k]) for k in both],
                ],
                [f"Learned against {BM25}", *[_signed(own["against"][BM25][k]) for k in both]],
            ],
        ),
        f"The learned weights are {_weight(own['weights']['model'])} for the sentence model and {_weight(own_recency)} for recency.",
        "## What the weights of the full ranker came out as",
        "One weight per input, fitted on all conversations. The three similarity scores are on the same footing (standardised within the question), so their weights can be compared with each other; recency runs from 0 to 1.",
        _table(
            [
                "Input",
                "Weight",
                "95% interval",
                f"Same sign in the {fits} held-out fits",
                f"Same sign fitted on one conversation alone (of {conversations})",
            ],
            [
                [
                    INPUT_NAMES[name],
                    _weight(fitted[name]),
                    f"{_weight(weights['jackknife_low'][name])} to {_weight(weights['jackknife_high'][name])}",
                    f"{weights['held_out_same_sign'][name]:.0%}",
                    str(weights["single_conversation_same_sign"][name]),
                ]
                for name in setup["inputs"]
            ],
        ),
        f"The interval is a jackknife over the {conversations} conversations. The held-out fits share all but one of their conversations, so their column says little; the fits on one conversation alone share nothing. These weights are what one would use. They are not themselves evaluated on anything: the held-out results above are the estimate of how they do.",
        "## What each input contributes",
        f"The ranker fitted again without one input, held out the same way. The difference is to the full ranker, at the top {HEADLINE_CUT}.",
        _table(
            ["Left out", f"Answered at k = {HEADLINE_CUT}", "Difference to the full ranker"],
            [
                [INPUT_NAMES[name], _pct(entry["answered"]), _signed(entry["difference"])]
                for name, entry in ablations.items()
            ],
        ),
        f"The app's formula gives recency a positive weight, and the fit gives it {_weight(recency)}. So its weight is also set by hand here, with the other three left as fitted on all conversations. These rankers have seen the conversations they are scored on; the checks below say how much that is worth for this ranker. At the top {HEADLINE_CUT}:",
        _table(
            ["Weight of recency", *[_weight(entry["recency"]) for entry in sweep]],
            [["Answered", *[_pct(entry["answered"]) for entry in sweep]]],
        ),
        f"Between {_weight(flat['from'])} and {_weight(flat['to'])}, in steps of {flat['step']:.2f}, the lowest result is {_pct(flat['lowest'])} and the highest {_pct(flat['highest'])}.",
        "## Without the speaker's name",
        "The same evaluation on the bare text of each turn. The benchmark's first results were on bare text, and it added the speaker's name after seeing them, so this is the presentation that was not chosen on the data.",
        _table(
            [
                "",
                *[f"With the speaker, k = {k}" for k in both],
                *[f"Text only, k = {k}" for k in both],
            ],
            [
                [BM25, *presentations(BM25)],
                [MODEL, *presentations(MODEL)],
                ["Scores added, no learning", *presentations(SUM)],
                [LEARNED, *presentations(LEARNED)],
                [f"Learned ranker against {BM25}", *presentations(LEARNED, BM25)],
                [f"Scores added against {BM25}", *presentations(SUM, BM25)],
                ["Learned ranker against the scores added", *presentations(LEARNED, SUM)],
            ],
        ),
        "Is the difference established?",
        _table(
            [
                "",
                *[f"With the speaker, k = {k}" for k in both],
                *[f"Text only, k = {k}" for k in both],
            ],
            [
                [
                    label,
                    *[
                        IN_A_CELL[word]
                        for source in (main, bare)
                        for word in verdicts(source, reference, name)
                    ],
                ]
                for label, reference, name in (
                    (f"Learned ranker against {BM25}", BM25, LEARNED),
                    (f"Scores added against {BM25}", BM25, SUM),
                    ("Learned ranker against the scores added", SUM, LEARNED),
                )
            ],
        ),
        "The weights fitted on bare text, next to those above:",
        _table(
            ["Input", "With the speaker", "Text only"],
            [
                [
                    INPUT_NAMES[name],
                    *[
                        f"{_weight(source['weights']['all_conversations'][name])} ({_weight(source['weights']['jackknife_low'][name])} to {_weight(source['weights']['jackknife_high'][name])})"
                        for source in (main, bare)
                    ],
                ]
                for name in setup["inputs"]
            ],
        ),
        "## Other settings",
        "The two settings of the ranker were fixed before the first run. These runs were made afterwards, to show how much the result depends on them. None was used to choose anything.",
        _table(
            ["Negatives per question", "C", f"Answered at k = {APP_CUT}", f"Answered at k = {HEADLINE_CUT}"],
            [
                default_row,
                *[
                    [
                        str(entry["negatives_per_question"]),
                        f"{entry['regularisation']:g}",
                        _pct(entry["answered"][app]),
                        _pct(entry["answered"][head]),
                    ]
                    for entry in results["sensitivity"]
                ],
            ],
        ),
        "## Checks",
        _bullets(
            [
                f"**Scored against labels moved to random turns.** The real held-out scores, with the evidence of every question moved to random turns of its conversation before scoring. No ranker can find evidence that was placed at random, so this has to come out at chance. It gives {_pct(controls['scored_against_moved_labels']['answered'])} at the top {HEADLINE_CUT}; chance is {_pct(controls['scored_against_moved_labels']['chance'])}. This checks the scoring, not the fitting.",
                f"**Trained on labels moved to random turns.** Every fit gets its own shuffle. Averaged over the {controls['trained_on_moved_labels']['fits']} fits the weights are {', '.join(f'{value:+.3f}' for value in moved_weights.values())}, in the order of the table above, against {', '.join(_weight(value) for value in fitted.values())} with the real labels. No single weight is larger than {controls['trained_on_moved_labels']['largest_weight']:.2f}, and a weight has its real sign in {', '.join(f'{value:.0%}' for value in controls['trained_on_moved_labels']['same_sign_as_real'].values())} of the fits."
                + moved_reading
                + f" The share of questions such a ranker answers is not a meaningful figure: a ranker with small weights still ranks by some direction, and over the fits the share runs from {_pct(controls['trained_on_moved_labels']['answered_lowest'])} to {_pct(controls['trained_on_moved_labels']['answered_highest'])} (median {_pct(controls['trained_on_moved_labels']['answered_median'])}).",
                f"**An input of pure noise.** Added as a fifth input, it gets a weight of {controls['noise_input']['noise_weight_mean']:+.3f} on average (at most {controls['noise_input']['noise_weight_largest']:.3f} in size in any fit), and the result at the top {HEADLINE_CUT} is {_pct(controls['noise_input']['answered'])}, against {_pct(methods[LEARNED][head]['mean'])} without it.",
                f"**Fitted and scored on the same conversations.** {_pct(seen['answered'])} at the top {HEADLINE_CUT}, against {_pct(methods[LEARNED][head]['mean'])} held out: {_signed(seen['difference'])}."
                + seen_reading,
                f"**The seed.** At the top {HEADLINE_CUT}, the {len(results['seeds'])} seeds give {', '.join(_pct(value) for value in results['seeds'])}."
                + seed_reading,
            ]
        ),
        "## By kind of question",
        f"All evidence in the top {HEADLINE_CUT}. No intervals: the smallest group has {min(results['kind_sizes'].values())} questions.",
        _table(
            ["Method", *results["by_kind"][order[0]]],
            [[name, *[_pct(value) for value in results["by_kind"][name].values()]] for name in order],
        ),
        "## What this shows, and what it does not",
        _bullets(
            [
                sum_heading
                + f" BM25 and the sentence model, each standardised within the question and added with equal weights, against {BM25}: {_judged(against[BM25][SUM][app])} at the top {APP_CUT} and {_judged(against[BM25][SUM][head])} at the top {HEADLINE_CUT}. The benchmark's rank fusion of the same two methods is {_judged(against[BM25][FUSION][app])} and {_judged(against[BM25][FUSION][head])}. What separates the two is that one adds scores and the other adds ranks. {sum_on_text}, where the same sum is {_judged(bare['against'][BM25][SUM][app])} and {_judged(bare['against'][BM25][SUM][head])}.",
                learn_heading
                + f" The learned ranker against the scores added: {_judged(against[SUM][LEARNED][app])} at the top {APP_CUT} and {_judged(against[SUM][LEARNED][head])} at the top {HEADLINE_CUT}. Against {BM25} it is {_judged(against[BM25][LEARNED][app])} and {_judged(against[BM25][LEARNED][head])}. Of that gain over {BM25}, the plain sum has {_points(against[BM25][SUM][app]['mean'])} of {_points(against[BM25][LEARNED][app]['mean'])} points at the top {APP_CUT} and {_points(against[BM25][SUM][head]['mean'])} of {_points(against[BM25][LEARNED][head]['mean'])} at the top {HEADLINE_CUT}.",
                (
                    "**On bare text the same comparisons come out the same way.**"
                    if same_way
                    else "**On bare text the same comparisons come out differently.**"
                )
                + f" The learned ranker against {BM25} is {_judged(bare['against'][BM25][LEARNED][app])} at the top {APP_CUT} and {_judged(bare['against'][BM25][LEARNED][head])} at the top {HEADLINE_CUT}, and against the scores added it is {_judged(bare['against'][SUM][LEARNED][app])} and {_judged(bare['against'][SUM][LEARNED][head])}.{which} The sentence model alone answers {_pct(bare['methods'][MODEL][head]['mean'])} on bare text and {_pct(methods[MODEL][head]['mean'])} with the speaker's name, at the top {HEADLINE_CUT}. The fitted weights are {_weight(bare['weights']['all_conversations']['model'])} for the model and {_weight(bare['weights']['all_conversations']['bm25'])} for BM25 on bare text, and {_weight(fitted['model'])} and {_weight(fitted['bm25'])} with the speaker's name.",
                own_heading
                + f" On the inputs the app's formula has, the learned ranker answers {_pct(own['answered'][head]['mean'])} at the top {HEADLINE_CUT}: {_judged(own['against'][HAND_SET_NAME][head])} against the hand-set weights, {_judged(own['against'][MODEL][head])} against the sentence model alone, and {_judged(own['against'][BM25][head])} against {BM25}. At the top {APP_CUT} the comparison with the sentence model alone is {_judged(own['against'][MODEL][app])}. Its weight for recency is {_weight(own_recency)}.{own_reading}{own_rest}",
                recency_heading
                + f" In the full ranker its weight is {_weight(recency)} ({_weight(weights['jackknife_low']['recency'])} to {_weight(weights['jackknife_high']['recency'])}), with the same sign in {weights['single_conversation_same_sign']['recency']} of the {conversations} fits on one conversation alone. Leaving it out changes the result at the top {HEADLINE_CUT} by {_signed(ablations['recency']['difference'])} points, and with the weight anywhere from {_weight(flat['from'])} to {_weight(flat['to'])} the result stays between {_pct(flat['lowest'])} and {_pct(flat['highest'])}. {at_the_extreme} {age_claim}: {_pct(age['evidence'])} of them are more than {age['days']} days before the last session, against {_pct(age['others'])} of the other turns, and with the conversations as the units the difference is {_judged(age['difference'])}. The questions of this dataset are about the whole of a conversation, not about its latest part.",
                hashing_heading
                + f" Its weight is {_weight(without_bm25)} when BM25 is left out, {_weight(without_model)} when the sentence model is left out, and {_weight(fitted['hashing'])} next to both. Its standardised score correlates at {results['hashing']['correlation_with_bm25']:.2f} with that of BM25. Leaving it out changes the result by {_signed(ablations['hashing']['difference'])} points.{hashing_reading}",
                "**What it does not show:** that any of these weights are right for the app. The app's memories are short extracted statements, not turns; they carry an importance, which this data does not have; and whether recent things matter more to a person talking to a companion is not something a dataset of two characters chatting can settle. What does carry over is the order of the questions to ask. Whether the app's recall should add a word-matching score to the model's is the first, and trying it needs no fitting. Answering it for the app needs data of the app's own kind, which needs the part of the benchmark that extracts memories with a model.",
            ]
        ),
    ]
    return "\n\n".join(blocks) + "\n"
