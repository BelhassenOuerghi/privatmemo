import numpy as np
import pytest

from ranker import evaluate
from ranker.evaluate import (
    SEEDS,
    fit_on_each_conversation,
    fit_on_everything,
    held_out,
    in_sample,
    shuffle_labels_within_questions,
)
from ranker.rankers import INPUTS, LearnedRanker, design_matrix

CONVERSATIONS = {0.0, 1.0, 2.0, 3.0}


def test_no_ranker_scores_a_conversation_it_was_fitted_on(features, solver):
    held_out(features, inputs=("bm25", "model", "conversation_number"), seeds=(1, 2))
    # Two seeds, four conversations: eight fits, each used for the scoring of what it left out.
    assert len(solver.fitted) == len(solver.scored) == 8
    left_out = []
    for given, scored in zip(solver.scored_by, solver.scored, strict=True):
        trained_on, scored_on = set(given[:, 2]), set(scored[:, 2])
        assert len(scored_on) == 1
        assert not trained_on & scored_on
        assert trained_on | scored_on == CONVERSATIONS
        left_out += scored_on
    # Every conversation is the one left out exactly once per seed.
    assert sorted(left_out) == sorted([*CONVERSATIONS] * 2)
    # And every fit is used: no ranker scores twice while another is fitted for nothing.
    assert {given.tobytes() for given in solver.scored_by} == {given.tobytes() for given in solver.fitted}


def test_every_row_gets_its_score_and_the_reported_weights_from_the_fit_that_left_its_conversation_out(
    features, solver
):
    result = held_out(features, inputs=("bm25", "model", "conversation_number"), seeds=(1,), keep_scores=True)
    assert result.scores is not None
    numbers = features.column("conversation_number")
    for given, scored, weights in zip(solver.scored_by, solver.scored, result.weights[0], strict=True):
        (conversation,) = set(scored[:, 2])
        assert conversation not in set(given[:, 2])
        # The kept scores of the conversation are that fit's scores, up to its intercept ...
        mine = result.scores[0][numbers == conversation]
        assert np.allclose(mine - mine[0], (scored - scored[0]) @ weights)
        # ... and the weights reported for the fold are those of a fit without that conversation.
        again = LearnedRanker(seed=1).fit(
            design_matrix(features, ("bm25", "model", "conversation_number")),
            features.labels,
            features.starts,
            features.counts,
            (features.conversations != f"conversation-{int(conversation)}")
            & (features.categories != evaluate.TRICK_CATEGORY),
        )
        assert np.allclose(again.weights, weights)


def test_trick_questions_are_never_fitted_on_but_are_scored(features, solver):
    held_out(features, inputs=("bm25", "model", "kind"), seeds=(1,))
    assert (features.categories == evaluate.TRICK_CATEGORY).any()
    assert all(evaluate.TRICK_CATEGORY not in set(given[:, 2]) for given in solver.fitted)
    assert all(evaluate.TRICK_CATEGORY in set(scored[:, 2]) for scored in solver.scored)


def test_held_out_results_have_one_row_per_seed_and_one_column_per_question(features):
    result = held_out(features)
    assert result.worst_ranks.shape == (len(SEEDS), len(features))
    assert result.weights.shape == (len(SEEDS), 4, len(INPUTS))
    assert result.weights_by_fold().shape == (4, len(INPUTS))
    assert result.folds.tolist() == sorted(set(features.conversations))
    assert result.scores is None
    answered = result.answered(1)
    assert answered.shape == (len(features),)
    assert ((answered >= 0) & (answered <= 1)).all()
    # The made-up data has a strong signal, so most questions are answered at the very top.
    assert answered.mean() > 0.5


def test_other_settings_are_passed_on_to_every_fit(features, solver):
    held_out(features, seeds=(1,), settings=LearnedRanker(negatives_per_question=3))
    # Three conversations of five answerable questions, one evidence turn and three negatives each.
    assert all(len(given) == 3 * 5 * 4 for given in solver.fitted)


def test_shuffling_moves_the_evidence_but_keeps_how_much_there_is(features):
    shuffled = shuffle_labels_within_questions(features, np.random.default_rng(1))
    for start, count in zip(features.starts, features.counts, strict=True):
        assert shuffled[start : start + count].sum() == features.labels[start : start + count].sum()
    assert (shuffled != features.labels).any()
    assert (shuffle_labels_within_questions(features, np.random.default_rng(1)) == shuffled).all()


def test_every_fit_on_shuffled_labels_gets_a_shuffle_of_its_own(features, monkeypatch):
    shuffles = []
    original = evaluate.shuffle_labels_within_questions

    def recording(features, rng):
        shuffles.append(original(features, rng))
        return shuffles[-1]

    monkeypatch.setattr(evaluate, "shuffle_labels_within_questions", recording)
    held_out(features, seeds=(1, 2), train_on_shuffled_labels=True)
    assert len(shuffles) == 2 * 4
    assert len({shuffle.tobytes() for shuffle in shuffles}) == len(shuffles)


def test_a_ranker_trained_on_shuffled_labels_learns_next_to_nothing(features):
    real = held_out(features).weights.reshape(-1, len(INPUTS))
    shuffled = held_out(features, train_on_shuffled_labels=True).weights.reshape(-1, len(INPUTS))
    signal = [INPUTS.index("bm25"), INPUTS.index("model")]
    assert np.abs(shuffled[:, signal].mean(axis=0)).max() < 0.25 * np.abs(real[:, signal].mean(axis=0)).min()


def test_scoring_is_against_the_true_labels_whatever_the_ranker_was_trained_on(features):
    result = held_out(features, seeds=(1,), train_on_shuffled_labels=True, keep_scores=True)
    assert result.scores is not None
    expected = evaluate.worst_rank_of_evidence(
        result.scores[0], features.labels, features.starts, features.counts
    )
    assert (result.worst_ranks[0] == expected).all()


def test_a_noise_input_gets_a_small_weight_and_changes_little(features):
    plain, noisy = held_out(features), held_out(features, noise=True)
    assert noisy.weights.shape[-1] == len(INPUTS) + 1
    assert np.abs(noisy.weights[..., -1].mean()) < 0.2
    assert abs(noisy.answered(4).mean() - plain.answered(4).mean()) < 0.15


def test_leaving_an_input_out_gives_a_ranker_with_one_weight_fewer(features):
    rest = tuple(name for name in INPUTS if name != "recency")
    assert held_out(features, inputs=rest, seeds=(1,)).weights.shape[-1] == len(INPUTS) - 1


def test_the_weights_to_use_are_fitted_on_everything_answerable_and_averaged_over_seeds(features, solver):
    weights = fit_on_everything(features, inputs=("bm25", "model", "kind"))
    assert weights.shape == (3,)
    assert len(solver.fitted) == len(SEEDS)
    assert all(set(given[:, 2]) == {1.0, 2.0, 3.0, 4.0} for given in solver.fitted)
    matrix = design_matrix(features, ("bm25", "model", "kind"))
    by_seed = [
        LearnedRanker(seed=seed)
        .fit(
            matrix,
            features.labels,
            features.starts,
            features.counts,
            features.categories != evaluate.TRICK_CATEGORY,
        )
        .weights
        for seed in SEEDS
    ]
    assert weights == pytest.approx(np.mean(by_seed, axis=0))


def test_a_fit_on_one_conversation_alone_is_given_that_conversation_only(features, solver):
    weights = fit_on_each_conversation(features, inputs=("bm25", "model", "conversation_number"), seeds=(1,))
    assert weights.shape == (4, 3)
    assert [set(given[:, 2]) for given in solver.fitted] == [{0.0}, {1.0}, {2.0}, {3.0}]


def test_fitted_and_scored_on_everything_gives_a_rank_per_seed_and_question(features):
    ranks = in_sample(features)
    assert ranks.shape == (len(SEEDS), len(features))
    assert (ranks >= 1).all()
