import json

import pytest

from common.checking import differences
from salience.__main__ import OUTPUT, check, files
from salience.classify import (
    CANDIDATE,
    HAND_WRITTEN,
    HASHING,
    INPUTS,
    LENGTH,
    MODEL,
    MODEL_AND_LENGTH,
    Classifier,
)
from salience.data import is_present, load
from salience.evaluate import (
    auroc,
    held_out,
    pass_rate,
    recall,
    recall_at_the_same_number,
    with_ties_ordered_by,
)
from salience.report import OTHER_SHARES, compute, render, weights_file


@pytest.fixture(scope="module")
def made_up():
    from conftest import make_turns

    return compute(make_turns())


def copy(results):
    return json.loads(json.dumps(results))


def test_the_results_are_plain_data_and_the_report_is_built_from_them_alone(made_up):
    assert json.loads(json.dumps(made_up)) == made_up
    text = render(made_up)
    assert render(copy(made_up)) == text
    for heading in (
        "## Read this first",
        "## How well each ranks the turns",
        "## The comparisons",
        "## As a gate, at the cost of the app's gate",
        "## Checks",
        "## Other settings",
        "## What this shows, and what it does not",
    ):
        assert heading in text
    assert "only 4 conversations" in text
    assert "## As a gate, at other costs" in text


def test_every_classifier_is_measured_and_compared_with_the_hand_written_score_and_with_length(made_up):
    names = {HAND_WRITTEN, LENGTH, HASHING, MODEL, MODEL_AND_LENGTH}
    assert set(made_up["methods"]) == names
    assert set(made_up["against"]) == {HAND_WRITTEN, LENGTH}
    assert set(made_up["against"][HAND_WRITTEN]) == names - {HAND_WRITTEN}
    assert set(made_up["against"][LENGTH]) == names - {LENGTH}
    # The hand-written score needs no threshold of its own: it has the app's gate.
    assert set(made_up["at_the_gates_cost"]) == names - {HAND_WRITTEN}
    assert made_up["setup"]["candidate"] == CANDIDATE


def test_what_the_report_computes_is_what_the_evaluation_gives(made_up):
    """Each kind of number, recomputed on the spot: a sign or a row taken from the wrong place fails here."""
    from conftest import make_turns

    turns = make_turns()
    run = held_out(turns, INPUTS[CANDIDATE], shares=OTHER_SHARES)
    hand, mine = auroc(turns, turns.salience), auroc(turns, run.scores)

    # The hand-written row is the score, not its gate; a difference is the classifier minus the reference.
    assert made_up["methods"][HAND_WRITTEN]["auroc"]["mean"] == pytest.approx(hand.mean())
    assert hand.mean() != pytest.approx(auroc(turns, turns.gate.astype(float)).mean())
    difference = made_up["against"][HAND_WRITTEN][CANDIDATE]["auroc"]
    assert difference["mean"] == pytest.approx((mine - hand).mean())
    assert difference["mean"] > 0 and difference["low"] < difference["mean"] < difference["high"]
    length = auroc(turns, held_out(turns, INPUTS[LENGTH]).scores)
    assert made_up["against"][LENGTH][CANDIDATE]["auroc"]["mean"] == pytest.approx((mine - length).mean())

    # The gate's row is the gate's, and the recall against it is the classifier's minus the gate's.
    assert made_up["gate"]["recall"]["mean"] == pytest.approx(recall(turns, turns.gate).mean())
    assert made_up["gate"]["passes"]["mean"] == pytest.approx(pass_rate(turns, turns.gate).mean())
    at_cost = made_up["at_the_gates_cost"][CANDIDATE]
    assert at_cost["recall"]["mean"] == pytest.approx(recall(turns, run.passes).mean())
    assert at_cost["recall_against_the_gate"]["mean"] == pytest.approx(
        (recall(turns, run.passes) - recall(turns, turns.gate)).mean()
    )
    assert at_cost["passes_against_the_gate"]["mean"] == pytest.approx(
        (pass_rate(turns, run.passes) - pass_rate(turns, turns.gate)).mean()
    )

    # At other shares: each classifier's recall minus the hand-written score's at the number of turns that
    # classifier passes, with the score's ties in a random order and with the longer turn first.
    by_length = with_ties_ordered_by(turns.salience, turns.words)
    for name, share in ((CANDIDATE, 0.3), (CANDIDATE, 0.5), (LENGTH, 0.2), (MODEL_AND_LENGTH, 0.4)):
        passes = held_out(turns, INPUTS[name], shares=OTHER_SHARES).passes_at[share]
        there = made_up["at_other_costs"][name][f"{share:g}"]
        at_random = recall_at_the_same_number(turns, turns.salience, passes)
        longer_first = recall_at_the_same_number(turns, by_length, passes)
        assert there["passes"]["mean"] == pytest.approx(pass_rate(turns, passes).mean())
        assert there["recall"]["mean"] == pytest.approx(recall(turns, passes).mean())
        assert there["hand_written_at_random"]["mean"] == pytest.approx(at_random.mean())
        assert there["against_at_random"]["mean"] == pytest.approx((recall(turns, passes) - at_random).mean())
        assert there["hand_written_by_length"]["mean"] == pytest.approx(longer_first.mean())
        assert there["against_by_length"]["mean"] == pytest.approx(
            (recall(turns, passes) - longer_first).mean()
        )
    # The shares differ from one another, and so do the classifiers.
    shares = made_up["at_other_costs"][CANDIDATE]
    assert shares["0.2"]["passes"]["mean"] < shares["0.3"]["passes"]["mean"] < shares["0.5"]["passes"]["mean"]
    assert made_up["at_other_costs"][LENGTH]["0.3"]["recall"] != shares["0.3"]["recall"]

    # The hand-written score's own settings: one per value, each passing at least as much as the one before.
    steps = made_up["settings_of_the_hand_written_score"]
    assert [step["at_least"] for step in steps] == sorted(set(turns.salience), reverse=True)
    assert [step["passes"] for step in steps] == sorted(step["passes"] for step in steps)
    assert steps[-1]["passes"] == 1.0 and steps[-1]["recall"] == 1.0
    assert any(step["passes"] == pytest.approx(made_up["gate"]["passes"]["mean"]) for step in steps)

    # The checks: moved labels give a coin, the real ones do not, and seeing a conversation does not hurt.
    controls = made_up["controls"]
    assert controls["scored_against_moved_labels"]["auroc"]["mean"] == pytest.approx(0.5, abs=0.06)
    assert controls["trained_on_moved_labels"]["auroc"]["mean"] == pytest.approx(0.5, abs=0.15)
    assert made_up["methods"][CANDIDATE]["auroc"]["mean"] > 0.75
    assert controls["fitted_on_everything"]["difference"]["mean"] > -0.01

    # The settings tried afterwards: each against the hand-written score, as the main row is.
    assert [(entry["regularisation"], entry["standardised"]) for entry in made_up["sensitivity"]] == [
        (0.01, False),
        (0.1, False),
        (10.0, False),
        (100.0, False),
        (1.0, True),
    ]
    for entry in made_up["sensitivity"]:
        assert entry["against_the_hand_written_score"]["mean"] == pytest.approx(entry["auroc"] - hand.mean())
        setting = Classifier(regularisation=entry["regularisation"], standardise=entry["standardised"])
        again = auroc(turns, held_out(turns, INPUTS[CANDIDATE], settings=setting).scores)
        assert entry["auroc"] == pytest.approx(again.mean())
    # The row with standardised inputs is a fit of its own, not the plain one again.
    standardised = made_up["sensitivity"][-1]
    assert standardised["standardised"] and standardised["auroc"] != pytest.approx(mine.mean(), abs=1e-9)


def test_the_weights_file_is_the_candidate_and_says_it_is_not_for_commercial_use(made_up):
    weights = weights_file(made_up)
    assert weights["weights"] == made_up["candidate"]["weights"] and len(weights["weights"]) == 8
    assert weights["threshold"] == made_up["candidate"]["threshold"]
    assert "Non-commercial use only" in weights["licence"]
    assert "Non-commercial use only" in render(made_up)


def with_difference(results, place, low, high):
    """The results with one interval of a difference replaced."""
    changed = copy(results)
    entry = changed
    for key in place[:-1]:
        entry = entry[key]
    entry[place[-1]] = {"mean": (low + high) / 2, "low": low, "high": high}
    return changed


INTERVALS = {"ahead": (0.02, 0.08), "behind": (-0.08, -0.02), "level": (-0.03, 0.04), "edge": (0.002, 0.05)}


@pytest.mark.parametrize(
    ("which", "claim"),
    [
        ("ahead", "ranks turns better than the app's hand-written score.**"),
        ("behind", "ranks turns worse than the app's hand-written score.**"),
        ("level", "is not shown to rank turns better than the app's hand-written score, or worse.**"),
        ("edge", "ranks turns better than the app's hand-written score is borderline.**"),
    ],
)
def test_the_claim_about_ranking_follows_the_interval(made_up, which, claim):
    text = render(with_difference(made_up, ("against", HAND_WRITTEN, CANDIDATE, "auroc"), *INTERVALS[which]))
    assert claim in text


@pytest.mark.parametrize(
    ("which", "claim"),
    [
        ("ahead", "**It ranks better than the length of a turn alone.**"),
        ("behind", "**The length of a turn alone ranks better.**"),
        ("level", "**It is not shown to rank better than the length of a turn alone, or worse.**"),
        ("edge", "**Whether it ranks better than the length of a turn alone is borderline.**"),
    ],
)
def test_the_claim_about_length_follows_the_interval(made_up, which, claim):
    text = render(with_difference(made_up, ("against", LENGTH, CANDIDATE, "auroc"), *INTERVALS[which]))
    assert claim in text
    assert "see more than the length" not in text


def test_what_the_vector_adds_to_the_length_is_said_when_it_adds_something(made_up):
    place = ("against", LENGTH, MODEL_AND_LENGTH, "auroc")
    adds = render(with_difference(made_up, place, *INTERVALS["ahead"]))
    assert "The vector does carry something the length does not: with the length added, it is +0.050" in adds
    does_not = render(with_difference(made_up, place, *INTERVALS["level"]))
    assert "does carry something" not in does_not and "With the length added, it is +0.005" in does_not


def test_why_length_matters_is_said_only_when_length_ranks_and_cited_turns_are_longer(made_up):
    longer = copy(made_up)
    longer["dataset"]["words_cited"], longer["dataset"]["words_others"] = 34.0, 20.0
    longer["methods"][LENGTH]["auroc"] = {"mean": 0.76, "low": 0.74, "high": 0.78}
    assert "because cited turns are longer: 34 words on average against 20" in render(longer)
    shorter = copy(longer)
    shorter["dataset"]["words_cited"] = 12.0
    assert "because cited turns are longer" not in render(shorter)
    # Longer on average, but a length that ranks no better than a coin explains nothing.
    useless = copy(longer)
    useless["methods"][LENGTH]["auroc"] = {"mean": 0.5, "low": 0.48, "high": 0.52}
    assert "because cited turns are longer" not in render(useless)


def test_the_claim_about_ranking_says_when_it_depends_on_the_setting(made_up):
    place = ("against", HAND_WRITTEN, CANDIDATE, "auroc")
    same, mixed = (
        with_difference(made_up, place, *INTERVALS["ahead"]),
        with_difference(made_up, place, *INTERVALS["ahead"]),
    )
    for entry in same["sensitivity"]:
        entry["against_the_hand_written_score"] = {"mean": 0.05, "low": 0.02, "high": 0.08}
    assert "It comes out the same way at every other setting tried." in render(same)
    for entry, (low, high) in zip(
        mixed["sensitivity"],
        [INTERVALS["behind"], INTERVALS["level"], *[INTERVALS["ahead"]] * 3],
        strict=True,
    ):
        entry["against_the_hand_written_score"] = {"mean": (low + high) / 2, "low": low, "high": high}
    text = render(mixed)
    assert (
        "That depends on the setting: with C = 0.01 it is behind, with C = 0.1 it is not established." in text
    )
    # The table of settings carries the verdict of each row.
    assert "| C = 0.01 | " in text and "| behind |" in text and "| C = 1, inputs standardised |" in text


def gate_results(results, candidate, others):
    """The results with the recall against the app's gate set for the candidate and for every other classifier."""
    changed = copy(results)
    for name, entry in changed["at_the_gates_cost"].items():
        low, high = INTERVALS[candidate if name == CANDIDATE else others]
        entry["recall_against_the_gate"] = {"mean": (low + high) / 2, "low": low, "high": high}
    return changed


def lower_costs(results, candidate, others, at_random="ahead"):
    """The results with the gate passing 58.8% of turns and the difference at every lower share set.

    `candidate` and `others` name the verdict against the hand-written score with its ties ordered
    by length, for the candidate and for every other classifier.
    """
    changed = copy(results)
    changed["gate"]["passes"] = {"mean": 0.588, "low": 0.56, "high": 0.62}
    changed["settings_of_the_hand_written_score"] = [
        {"at_least": 0.85, "passes": 0.052, "recall": 0.094},
        {"at_least": 0.55, "passes": 0.111, "recall": 0.219},
        {"at_least": 0.45, "passes": 0.588, "recall": 0.811},
        {"at_least": 0.1, "passes": 0.98, "recall": 0.996},
        {"at_least": 0.0, "passes": 1.0, "recall": 1.0},
    ]
    for name, by_share in changed["at_other_costs"].items():
        for entry in by_share.values():
            pairs = (
                ("against_by_length", candidate if name == CANDIDATE else others),
                ("against_at_random", at_random),
            )
            for key, which in pairs:
                low, high = INTERVALS[which]
                entry[key] = {"mean": (low + high) / 2, "low": low, "high": high}
    return changed


def set_at(results, name, share, which):
    low, high = INTERVALS[which]
    results["at_other_costs"][name][share]["against_by_length"] = {
        "mean": (low + high) / 2,
        "low": low,
        "high": high,
    }


def test_the_outcome_for_the_apps_gate_follows_what_the_classifiers_do_at_its_cost_and_below(made_up):
    # Ahead of a random order among the ties, level with the longer turn first: the length does it.
    nothing = render(lower_costs(gate_results(made_up, "level", "level"), "level", "level"))
    assert "it is not shown to let more of the cited turns through, or fewer.**" in nothing
    assert (
        "it is not shown to do better than the hand-written score once that score's ties are ordered by length.**"
        in nothing
    )
    assert "**So nothing here is a reason to replace the app's gate.**" in nothing
    assert "the length of the turn gives one that no classifier here is shown to beat" in nothing
    assert "a learned score is the way" not in nothing

    behind = render(lower_costs(gate_results(made_up, "level", "level"), "behind", "level"))
    assert (
        "it does worse than the hand-written score once that score's ties are ordered by length.**" in behind
    )
    assert "**So nothing here is a reason to replace the app's gate.**" in behind

    cheaper = render(lower_costs(gate_results(made_up, "level", "level"), "ahead", "level"))
    assert "than the hand-written score, even with that score's ties ordered by length.**" in cheaper
    assert "To pass fewer, a learned score is the way.**" in cheaper
    assert (
        "ahead of the hand-written score even with its ties ordered by length: sentence model vector."
        in cheaper
    )

    at_the_gate = render(lower_costs(gate_results(made_up, "ahead", "level"), "level", "level"))
    assert ", it lets more of the cited turns through.**" in at_the_gate
    assert "nothing here is a reason to replace" not in at_the_gate
    assert (
        "a learned classifier lets more of the cited turns through than the gate**: sentence model vector."
        in at_the_gate
    )

    # Another classifier ahead at the gate is enough for the outcome to change, whatever the candidate does.
    another = render(lower_costs(gate_results(made_up, "behind", "ahead"), "level", "level"))
    assert ", it lets fewer of the cited turns through.**" in another
    assert "nothing here is a reason to replace" not in another


def test_every_classifier_counts_below_the_gate_not_only_the_candidate_and_the_best(made_up):
    # The candidate level, every other classifier ahead at every lower share.
    others = render(lower_costs(gate_results(made_up, "level", "level"), "level", "ahead"))
    assert "To pass fewer, a learned score is the way.**" in others
    assert "nothing here is a reason to replace the app's gate.**" not in others
    outcome = next(line for line in others.split("\n") if "To pass fewer, a learned score is the way" in line)
    for name in (LENGTH, HASHING, MODEL_AND_LENGTH):
        assert f"{name[0].lower()}{name[1:]}" in outcome.split("ties ordered by length: ")[-1]


def test_one_share_ahead_is_not_the_strong_conclusion(made_up):
    mixed = lower_costs(gate_results(made_up, "level", "level"), "behind", "behind")
    set_at(mixed, MODEL_AND_LENGTH, "0.3", "ahead")
    text = render(mixed)
    assert "a learned score is the way" not in text
    assert "and below it the picture is mixed.**" in text
    assert "ahead at some lower shares and not at others: sentence model vector and length." in text
    # The candidate is behind everywhere, and its own heading says so.
    assert "it does worse than the hand-written score once that score's ties are ordered by length.**" in text

    # A classifier that is neither the candidate nor the best at ranking counts as well.
    best = max(made_up["methods"], key=lambda name: made_up["methods"][name]["auroc"]["mean"])
    other = next(name for name in (LENGTH, HASHING, MODEL_AND_LENGTH) if name != best)
    elsewhere = lower_costs(gate_results(made_up, "level", "level"), "level", "level")
    set_at(elsewhere, other, "0.2", "ahead")
    assert f"ahead at some lower shares and not at others: {other[0].lower()}{other[1:]}." in render(
        elsewhere
    )

    some = lower_costs(gate_results(made_up, "level", "level"), "level", "level")
    set_at(some, CANDIDATE, "0.3", "ahead")
    assert (
        "it is ahead of the hand-written score with its ties ordered by length at some shares and not at others.**"
        in render(some)
    )
    worse_at_some = lower_costs(gate_results(made_up, "level", "level"), "level", "level")
    set_at(worse_at_some, CANDIDATE, "0.4", "behind")
    assert "once that score's ties are ordered by length, and worse at some shares.**" in render(
        worse_at_some
    )


def test_only_shares_below_what_the_gate_passes_count_as_passing_fewer(made_up):
    # A gate that passes a fifth of the turns: none of the shares tried is clearly fewer.
    tight = lower_costs(gate_results(made_up, "level", "level"), "ahead", "ahead")
    tight["gate"]["passes"] = {"mean": 0.22, "low": 0.2, "high": 0.24}
    text = render(tight)
    assert "Set to pass fewer turns" not in text and "To pass fewer" not in text
    assert (
        "**So nothing here is a reason to replace the app's gate**: at the share of turns it passes" in text
    )
    # A gate at 45%: 20, 30 and 40% are fewer, and only they are quoted in the conclusion.
    wider = lower_costs(gate_results(made_up, "level", "level"), "level", "level")
    wider["gate"]["passes"] = {"mean": 0.45, "low": 0.43, "high": 0.47}
    sentence = next(
        line for line in render(wider).split("\n") if line.startswith("- **Set to pass fewer turns")
    )
    assert " at 20%" in sentence and " at 40%" in sentence and " at 50%" not in sentence


def test_the_next_setting_below_the_gate_is_read_from_the_settings_of_the_score(made_up):
    text = render(lower_costs(gate_results(made_up, "level", "level"), "level", "level"))
    assert "has 5 values. Below the 58.8% of turns its gate passes, its next setting passes 11.1%" in text
    # The widest gap among the settings is elsewhere; the one that matters is still the one below the gate.
    changed = lower_costs(gate_results(made_up, "level", "level"), "level", "level")
    changed["settings_of_the_hand_written_score"] = [
        {"at_least": 0.9, "passes": 0.02, "recall": 0.05},
        {"at_least": 0.55, "passes": 0.5, "recall": 0.7},
        {"at_least": 0.45, "passes": 0.588, "recall": 0.811},
        {"at_least": 0.0, "passes": 1.0, "recall": 1.0},
    ]
    assert "its next setting passes 50.0%" in render(changed)


def test_the_cost_is_called_the_gates_only_when_the_classifier_passes_about_as_much(made_up):
    near, far = copy(made_up), copy(made_up)
    near["at_the_gates_cost"][CANDIDATE]["passes_against_the_gate"] = {
        "mean": -0.016,
        "low": -0.05,
        "high": 0.02,
    }
    far["at_the_gates_cost"][CANDIDATE]["passes_against_the_gate"] = {"mean": 0.31, "low": 0.25, "high": 0.37}
    assert "**At the cost of the app's gate, " in render(near)
    assert "**Near the cost of the app's gate, " in render(
        far
    ) and "**At the cost of the app's gate, " not in render(far)


def test_the_best_at_ranking_is_named_when_it_is_not_the_candidate(made_up):
    other = copy(made_up)
    other["methods"][MODEL_AND_LENGTH]["auroc"]["mean"] = 0.99
    assert "**The best at ranking is another one: sentence model vector and length.**" in render(other)
    candidate_first = copy(made_up)
    candidate_first["methods"][CANDIDATE]["auroc"]["mean"] = 0.99
    assert "The best at ranking is another one" not in render(candidate_first)


def test_the_checks_are_read_from_their_numbers(made_up):
    coin = {"mean": 0.495, "low": 0.47, "high": 0.52}
    off = {"mean": 0.62, "low": 0.58, "high": 0.66}
    for place in ("trained_on_moved_labels", "scored_against_moved_labels"):
        fine, wrong = copy(made_up), copy(made_up)
        fine["controls"][place]["auroc"], wrong["controls"][place]["auroc"] = coin, off
        line = next(line for line in render(fine).split("\n") if line.startswith("- **") and "0.495" in line)
        assert "no better than a coin" in line
        line = next(line for line in render(wrong).split("\n") if line.startswith("- **") and "0.620" in line)
        assert "not what a coin gives" in line

    seen, unseen = copy(made_up), copy(made_up)
    seen["controls"]["fitted_on_everything"]["difference"] = {"mean": 0.05, "low": 0.04, "high": 0.06}
    unseen["controls"]["fitted_on_everything"]["difference"] = {"mean": 0.002, "low": -0.002, "high": 0.006}
    assert "It does better on conversations it has seen, by 0.050" in render(seen)
    assert "Having seen a conversation gains it next to nothing." in render(unseen)


def test_the_check_passes_on_what_was_just_written_and_fails_on_a_hand_edit(made_up, tmp_path):
    for name, text in files(made_up).items():
        (tmp_path / name).write_text(text)
    assert check(made_up, tmp_path) == []

    report = (tmp_path / "RESULTS.md").read_text()
    (tmp_path / "RESULTS.md").write_text(report.replace("0.", "1.", 1))
    assert any("RESULTS.md" in line for line in check(made_up, tmp_path))
    (tmp_path / "RESULTS.md").write_text(report)

    changed = copy(made_up)
    changed["methods"][CANDIDATE]["auroc"]["mean"] += 0.01
    found = check(changed, tmp_path)
    assert len(found) == 1 and "/methods/Sentence model vector/auroc/mean" in found[0]

    # Numbers that agree, on two sides of a line the report draws.
    edge = with_difference(made_up, ("against", HAND_WRITTEN, CANDIDATE, "auroc"), 0.0054, 0.05)
    for name, text in files(edge).items():
        (tmp_path / name).write_text(text)
    fresh = with_difference(made_up, ("against", HAND_WRITTEN, CANDIDATE, "auroc"), 0.0046, 0.05)
    assert differences(edge, fresh) == []
    assert any("reads differently" in line for line in check(fresh, tmp_path))


@pytest.mark.skipif(not is_present(), reason="run `pnpm benchmark:features` first")
def test_the_committed_results_report_and_weights_are_what_the_code_gives():
    assert check(compute(load()), OUTPUT) == []
