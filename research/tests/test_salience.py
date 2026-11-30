import json

import numpy as np
import pytest

from salience import evaluate
from salience.classify import CANDIDATE, INPUTS, MODEL, Classifier, design
from salience.data import NAME, is_present, load
from salience.evaluate import (
    auroc,
    average_precision,
    fitted_on_everything,
    held_out,
    pass_rate,
    precision,
    recall,
    shuffle_within_conversations,
    threshold_at_the_gates_cost,
)

# ------------------------------------------------------------------------------------ the file


def write(folder, rows=3, said_rows=None, width=None, dims=(2, 3)):
    """A small turn file as the exporter writes it: four columns, then two vectors."""
    columns = ["label", "salience", "gate", "words"]
    true_width = len(columns) + sum(dims)
    np.arange(rows * true_width, dtype="<f4").tofile(folder / f"{NAME}.f32")
    (folder / f"{NAME}.json").write_text(
        json.dumps(
            {
                "revision": "abc",
                "columns": columns,
                "vectors": [{"name": "model", "dim": dims[0]}, {"name": "hashing", "dim": dims[1]}],
                "width": width or true_width,
                "rows": said_rows or rows,
                "turns": [
                    {"id": f"D1:{row + 1}", "conversation": "a" if row < 2 else "b"} for row in range(rows)
                ],
            }
        )
    )


def test_a_turn_file_is_read_as_columns_and_two_vectors_per_turn(tmp_path):
    assert not is_present(tmp_path)
    write(tmp_path)
    assert is_present(tmp_path)
    turns = load(tmp_path)
    assert len(turns) == 3
    # A row is 9 values: label, salience, gate, words, two of the model, three of hashing.
    assert turns.salience.tolist() == [1, 10, 19]
    assert turns.words.tolist() == [3, 12, 21]
    assert turns.labels.tolist() == [False, True, True] and turns.gate.tolist() == [True, True, True]
    assert turns.vectors["model"].tolist() == [[4, 5], [13, 14], [22, 23]]
    assert turns.vectors["hashing"][0].tolist() == [6, 7, 8]
    assert turns.conversations.tolist() == ["a", "a", "b"]
    assert turns.revision == "abc"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"width": 8}, "do not add up"),
        ({"said_rows": 4}, "turns are described"),
    ],
)
def test_a_turn_file_that_does_not_add_up_is_refused(tmp_path, change, message):
    write(tmp_path, **change)
    with pytest.raises(ValueError, match=message):
        load(tmp_path)


def test_a_turn_file_of_the_wrong_size_is_refused(tmp_path):
    write(tmp_path)
    np.arange(10, dtype="<f4").tofile(tmp_path / f"{NAME}.f32")
    with pytest.raises(ValueError, match="expected 3 rows of 9 values"):
        load(tmp_path)


# ----------------------------------------------------------------------------- the classifiers


def test_a_classifier_sees_the_parts_it_is_named_for_side_by_side(turns):
    assert design(turns, ("model",)).shape == (len(turns), 8)
    both = design(turns, ("model", "length"))
    assert both.shape == (len(turns), 9)
    assert both[:, :8] == pytest.approx(turns.vectors["model"])
    assert both[:, 8] == pytest.approx(np.log1p(turns.words))
    assert CANDIDATE == MODEL and INPUTS[CANDIDATE] == ("model",)


def test_a_fit_is_given_the_selected_rows_and_no_others(turns, classifier_solver):
    matrix = design(turns, ("model", "conversation_number"))
    Classifier().fit(matrix, turns.labels, turns.conversations == "conversation-2")
    (given,) = classifier_solver.fitted
    assert set(given[:, -1]) == {2.0} and len(given) == 60


def test_a_classifier_learns_where_the_signal_is_and_has_no_seed(turns):
    matrix = design(turns, ("model",))
    everything = np.ones(len(turns), dtype=bool)
    first, second = (
        Classifier().fit(matrix, turns.labels, everything),
        Classifier().fit(matrix, turns.labels, everything),
    )
    assert first.weights == pytest.approx(second.weights)
    # The made-up data puts the signal in the first dimension of the sentence vector.
    assert first.weights[0] > 2 * np.abs(first.weights[1:]).max()
    assert first.score(matrix)[turns.labels].mean() > first.score(matrix)[~turns.labels].mean()


# ------------------------------------------------------------------------------ the evaluation

NUMBERS = {0.0, 1.0, 2.0, 3.0}


def test_no_classifier_scores_for_the_result_a_conversation_it_was_fitted_on(turns, classifier_solver):
    held_out(turns, ("model", "conversation_number"))
    assert len(classifier_solver.fitted) == 4
    left_out = []
    for given, scored in zip(classifier_solver.scored_by, classifier_solver.scored, strict=True):
        trained_on, scored_on = set(given[:, -1]), set(scored[:, -1])
        if scored_on == trained_on:
            continue  # the scoring of its own training rows, for the threshold
        assert len(scored_on) == 1 and not trained_on & scored_on
        assert trained_on | scored_on == NUMBERS
        left_out += scored_on
    assert sorted(left_out) == sorted(NUMBERS)


def test_held_out_scores_and_passes_are_those_of_a_fit_without_the_conversation(turns):
    parts = ("model",)
    result = held_out(turns, parts)
    matrix = design(turns, parts)
    assert result.folds.tolist() == sorted(set(turns.conversations))
    for fold in result.folds:
        test = turns.conversations == fold
        reference = Classifier().fit(matrix, turns.labels, ~test)
        assert result.scores[test] == pytest.approx(reference.score(matrix[test]))
        # The threshold comes from the conversations the classifier was fitted on, and from their gate.
        threshold = np.quantile(reference.score(matrix[~test]), 1 - turns.gate[~test].mean())
        assert (result.passes[test] == (reference.score(matrix[test]) >= threshold)).all()


def test_the_threshold_passes_the_share_of_turns_the_gate_passes():
    scores = np.arange(100.0)
    gate = np.arange(100) < 30
    threshold = threshold_at_the_gates_cost(scores, gate)
    assert (scores >= threshold).mean() == pytest.approx(0.30, abs=0.01)
    # A gate that passes everything, or nothing.
    assert (scores >= threshold_at_the_gates_cost(scores, np.ones(100, dtype=bool))).all()
    assert (scores >= threshold_at_the_gates_cost(scores, np.zeros(100, dtype=bool))).sum() == 1


def test_on_a_conversation_it_has_not_seen_a_classifier_passes_about_the_share_the_gate_does(turns):
    result = held_out(turns, ("model",))
    assert pass_rate(turns, result.passes).mean() == pytest.approx(
        pass_rate(turns, turns.gate).mean(), abs=0.08
    )


def test_shuffling_moves_the_cited_turns_but_keeps_how_many_each_conversation_has(turns):
    shuffled = shuffle_within_conversations(turns, np.random.default_rng(1))
    for name in set(turns.conversations):
        mine = turns.conversations == name
        assert shuffled[mine].sum() == turns.labels[mine].sum()
    assert (shuffled != turns.labels).any()
    assert (shuffle_within_conversations(turns, np.random.default_rng(1)) == shuffled).all()


def test_other_labels_are_fitted_on_fold_by_fold(turns):
    asked = []

    def moved(fold: int) -> np.ndarray:
        asked.append(fold)
        return shuffle_within_conversations(turns, np.random.default_rng([7, fold]))

    held_out(turns, ("model",), training_labels=moved)
    assert asked == [0, 1, 2, 3]


def test_fitted_on_moved_labels_a_classifier_ranks_no_better_than_a_coin(turns):
    # One shuffle on data this small can land anywhere near a half; many of them average to it.
    areas = [
        auroc(
            turns,
            held_out(
                turns,
                ("model",),
                training_labels=lambda fold, seed=seed: shuffle_within_conversations(
                    turns, np.random.default_rng([seed, fold])
                ),
            ).scores,
        ).mean()
        for seed in range(30)
    ]
    assert np.mean(areas) == pytest.approx(0.5, abs=0.06)
    assert auroc(turns, held_out(turns, ("model",)).scores).mean() > 0.75


def test_other_settings_are_used_for_every_fit(turns, monkeypatch):
    seen = []
    original = Classifier.fit

    def recording(self, *args, **kwargs):
        seen.append(self.regularisation)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Classifier, "fit", recording)
    held_out(turns, ("model",), settings=Classifier(regularisation=0.1))
    assert seen == [0.1] * 4


def test_the_measures_are_taken_conversation_by_conversation():
    from salience.data import Turns

    labels = np.array([True, False, True, False, True, True, False, False])
    scores = np.array([0.9, 0.1, 0.8, 0.7, 0.2, 0.9, 0.5, 0.1])
    passes = scores >= 0.6
    turns = Turns(
        labels=labels,
        salience=scores,
        gate=passes,
        words=np.ones(8),
        vectors={},
        conversations=np.repeat(["a", "b"], 4),
    )
    # a: both cited turns above both others. b: one cited turn below one other.
    assert auroc(turns, scores).tolist() == [1.0, 0.75]
    assert average_precision(turns, scores)[0] == 1.0
    assert recall(turns, passes).tolist() == [1.0, 0.5]
    assert pass_rate(turns, passes).tolist() == [0.75, 0.25]
    assert precision(turns, passes) == pytest.approx([2 / 3, 1.0])
    assert precision(turns, np.zeros(8, dtype=bool)).tolist() == [0.0, 0.0]
    # Against other labels, when asked.
    assert auroc(turns, scores, ~labels).tolist() == [0.0, 0.25]


def test_the_classifier_to_use_is_fitted_on_every_conversation(turns, classifier_solver):
    classifier, threshold = fitted_on_everything(turns, ("model", "conversation_number"))
    assert set(classifier_solver.fitted[0][:, -1]) == NUMBERS
    scores = classifier.score(design(turns, ("model", "conversation_number")))
    assert (scores >= threshold).mean() == pytest.approx(turns.gate.mean(), abs=0.01)
    assert evaluate.SEEDS == (1, 2, 3, 4, 5)
