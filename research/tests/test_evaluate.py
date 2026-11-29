import numpy as np

from ranker import evaluate
from ranker.evaluate import SEEDS, fit_on_everything, held_out, shuffle_labels_within_questions
from ranker.rankers import INPUTS, LearnedRanker


def test_every_question_is_scored_by_a_ranker_that_did_not_see_its_conversation(features, monkeypatch):
    seen: list[tuple[set[str], set[str]]] = []
    original = LearnedRanker.fit

    def recording_fit(self, matrix, labels, starts, counts, questions):
        trained_on = set(features.conversations[questions])
        seen.append((trained_on, set(features.conversations) - trained_on))
        return original(self, matrix, labels, starts, counts, questions)

    monkeypatch.setattr(LearnedRanker, "fit", recording_fit)
    held_out(features, seeds=(1,))

    folds = sorted(set(features.conversations))
    assert len(seen) == len(folds)
    # Each fit leaves exactly one conversation out, and each conversation is left out once.
    assert sorted(left_out.pop() for _, left_out in seen) == folds
    assert all(len(trained_on) == len(folds) - 1 for trained_on, _ in seen)


def test_trick_questions_are_not_trained_on(features, monkeypatch):
    masks = []
    original = LearnedRanker.fit

    def recording_fit(self, matrix, labels, starts, counts, questions):
        masks.append(questions.copy())
        return original(self, matrix, labels, starts, counts, questions)

    monkeypatch.setattr(LearnedRanker, "fit", recording_fit)
    held_out(features, seeds=(1,))
    trick = features.categories == evaluate.TRICK_CATEGORY
    assert trick.any()
    assert not any((mask & trick).any() for mask in masks)


def test_held_out_results_have_one_row_per_seed_and_one_column_per_question(features):
    result = held_out(features)
    assert result.worst_ranks.shape == (len(SEEDS), len(features))
    assert result.weights.shape == (len(SEEDS), len(set(features.conversations)), len(INPUTS))
    answered = result.answered(1)
    assert answered.shape == (len(features),)
    assert ((answered >= 0) & (answered <= 1)).all()
    # The made-up data has a strong signal, so most questions are answered at the very top.
    assert answered.mean() > 0.5


def test_shuffling_moves_the_evidence_but_keeps_how_much_there_is(features):
    shuffled = shuffle_labels_within_questions(features, seed=1)
    for start, count in zip(features.starts, features.counts, strict=True):
        assert shuffled[start : start + count].sum() == features.labels[start : start + count].sum()
    assert (shuffled != features.labels).any()
    assert (shuffle_labels_within_questions(features, seed=1) == shuffled).all()


def test_a_ranker_trained_on_shuffled_labels_learns_next_to_nothing(features):
    real = held_out(features).weights.reshape(-1, len(INPUTS))
    shuffled = held_out(features, shuffled_labels=True).weights.reshape(-1, len(INPUTS))
    signal = [INPUTS.index("bm25"), INPUTS.index("model")]
    assert np.abs(shuffled[:, signal].mean(axis=0)).max() < 0.25 * np.abs(real[:, signal].mean(axis=0)).min()


def test_a_noise_input_gets_a_small_weight_and_changes_little(features):
    plain, noisy = held_out(features), held_out(features, noise=True)
    assert noisy.weights.shape[-1] == len(INPUTS) + 1
    assert np.abs(noisy.weights[..., -1].mean()) < 0.2
    assert abs(noisy.answered(4).mean() - plain.answered(4).mean()) < 0.15


def test_leaving_an_input_out_gives_a_ranker_with_one_weight_fewer(features):
    rest = tuple(name for name in INPUTS if name != "recency")
    assert held_out(features, inputs=rest, seeds=(1,)).weights.shape[-1] == len(INPUTS) - 1


def test_the_weights_to_use_are_fitted_on_everything_and_averaged_over_seeds(features):
    weights = fit_on_everything(features)
    assert weights.shape == (len(INPUTS),)
    assert np.allclose(weights, fit_on_everything(features))
    by_seed = [
        LearnedRanker(seed=seed)
        .fit(
            evaluate.design_matrix(features),
            features.labels,
            features.starts,
            features.counts,
            features.categories != evaluate.TRICK_CATEGORY,
        )
        .weights
        for seed in SEEDS
    ]
    assert np.allclose(weights, np.mean(by_seed, axis=0))
