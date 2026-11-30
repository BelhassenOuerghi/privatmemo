import json

import pytest

from common.checking import differences
from salience.__main__ import OUTPUT, check, files
from salience.classify import CANDIDATE, HAND_WRITTEN, HASHING, LENGTH, MODEL, MODEL_AND_LENGTH
from salience.data import is_present, load
from salience.report import compute, render, weights_file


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


def test_every_classifier_is_measured_and_compared_with_the_hand_written_score_and_with_length(made_up):
    names = {HAND_WRITTEN, LENGTH, HASHING, MODEL, MODEL_AND_LENGTH}
    assert set(made_up["methods"]) == names
    assert set(made_up["against"]) == {HAND_WRITTEN, LENGTH}
    assert set(made_up["against"][HAND_WRITTEN]) == names - {HAND_WRITTEN}
    assert set(made_up["against"][LENGTH]) == names - {LENGTH}
    # The hand-written score needs no threshold of its own: it has the app's gate.
    assert set(made_up["at_the_gates_cost"]) == names - {HAND_WRITTEN}
    assert made_up["setup"]["candidate"] == CANDIDATE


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
        ("ahead", "**It sees more than the length of a turn.**"),
        ("behind", "**The length of a turn alone does better.**"),
        ("level", "**It is not shown to see more than the length of a turn.**"),
        ("edge", "**Whether it sees more than the length of a turn is borderline.**"),
    ],
)
def test_the_claim_about_length_follows_the_interval(made_up, which, claim):
    text = render(with_difference(made_up, ("against", LENGTH, CANDIDATE, "auroc"), *INTERVALS[which]))
    assert claim in text


def test_why_length_matters_is_said_only_when_cited_turns_are_longer(made_up):
    assert "because cited turns are longer" in render(made_up)
    shorter = copy(made_up)
    shorter["dataset"]["words_cited"], shorter["dataset"]["words_others"] = 12.0, 20.0
    assert "because cited turns are longer" not in render(shorter)


def gate_results(results, candidate, others):
    """The results with the recall against the app's gate set for the candidate and for every other classifier."""
    changed = copy(results)
    for name, entry in changed["at_the_gates_cost"].items():
        low, high = INTERVALS[candidate if name == CANDIDATE else others]
        entry["recall_against_the_gate"] = {"mean": (low + high) / 2, "low": low, "high": high}
    return changed


def test_the_outcome_for_the_apps_gate_follows_what_the_classifiers_do_at_its_cost(made_up):
    none_ahead = render(gate_results(made_up, "level", "level"))
    assert "it is not shown to let more of the cited turns through, or fewer.**" in none_ahead
    assert "**So nothing here is a reason to replace the app's gate.**" in none_ahead

    candidate_ahead = render(gate_results(made_up, "ahead", "level"))
    assert (
        "**At the same cost as the app's gate, it lets more of the cited turns through.**" in candidate_ahead
    )
    assert "nothing here is a reason to replace" not in candidate_ahead
    assert "a learned classifier lets more of the cited turns through than the gate" in candidate_ahead

    # Another classifier ahead is enough for the outcome to change, whatever the candidate does.
    another_ahead = render(gate_results(made_up, "behind", "ahead"))
    assert "it lets fewer of the cited turns through.**" in another_ahead
    assert "nothing here is a reason to replace" not in another_ahead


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
