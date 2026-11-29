import numpy as np
import pytest

from ranker.rankers import (
    INPUTS,
    LearnedRanker,
    baselines,
    design_matrix,
    hand_set,
    reciprocal_rank_fusion,
    within_question_z,
)


def test_standardising_is_done_inside_each_question():
    values = np.array([1.0, 2.0, 3.0, 10.0, 10.0, 40.0, 70.0])
    z = within_question_z(values, np.array([0, 3]), np.array([3, 4]))
    for segment in (z[:3], z[3:]):
        assert segment.mean() == pytest.approx(0)
        assert segment.std() == pytest.approx(1)
    # The order inside a question is kept.
    assert np.argsort(z[:3]).tolist() == [0, 1, 2]


def test_a_score_that_is_the_same_for_every_turn_becomes_zero_not_a_division_by_zero():
    z = within_question_z(np.array([5.0, 5.0, 5.0]), np.array([0]), np.array([3]))
    assert z.tolist() == [0.0, 0.0, 0.0]


def test_rank_fusion_gives_the_order_the_benchmark_gives():
    # Turns a, b, c. One ranking is a, b, c; the other c, b, a. The benchmark's own test expects a, c, b.
    first, second = np.array([3.0, 2.0, 1.0]), np.array([1.0, 2.0, 3.0])
    fused = reciprocal_rank_fusion(first, second, np.array([0]), np.array([3]))
    assert np.argsort(-fused, kind="stable").tolist() == [0, 2, 1]
    assert fused[0] == pytest.approx(1 / 61 + 1 / 63)


def test_the_hand_set_formula_is_the_apps(features):
    scores = hand_set(features)
    relevance = np.maximum(0, features.column("model"))
    assert scores == pytest.approx(0.5 * relevance + 0.2 * features.column("recency") + 0.3 * 0.5)


def test_the_baselines_are_one_score_per_row(features):
    for name, scores in baselines(features).items():
        assert scores.shape == (len(features.values),), name


def test_the_design_matrix_has_one_column_per_input_and_optionally_one_of_noise(features):
    assert design_matrix(features).shape == (len(features.values), len(INPUTS))
    with_noise = design_matrix(features, noise_seed=3)
    assert with_noise.shape[1] == len(INPUTS) + 1
    assert design_matrix(features, noise_seed=3)[:, -1] == pytest.approx(with_noise[:, -1])
    # Recency is passed through as it is; the similarity scores are standardised.
    assert design_matrix(features)[:, INPUTS.index("recency")] == pytest.approx(features.column("recency"))


def test_the_ranker_learns_which_scores_to_trust(features):
    matrix = design_matrix(features, noise_seed=1)
    everything = np.ones(len(features), dtype=bool)
    ranker = LearnedRanker(seed=1).fit(matrix, features.labels, features.starts, features.counts, everything)
    weights = dict(zip([*INPUTS, "noise"], ranker.weights, strict=True))
    # The made-up data puts the signal in BM25 and the model, and none in the noise column.
    assert weights["bm25"] > 0.5 and weights["model"] > 0.5
    assert abs(weights["noise"]) < 0.3
    # Scores rank the evidence turn first far more often than chance would.
    first = [
        np.argmax(ranker.score(matrix[start : start + count]))
        == np.argmax(features.labels[start : start + count])
        for start, count in zip(features.starts, features.counts, strict=True)
    ]
    assert np.mean(first) > 0.5


def test_the_same_seed_gives_the_same_ranker(features):
    matrix = design_matrix(features)
    everything = np.ones(len(features), dtype=bool)
    fit = lambda seed: LearnedRanker(seed=seed).fit(  # noqa: E731
        matrix, features.labels, features.starts, features.counts, everything
    )
    assert fit(4).weights == pytest.approx(fit(4).weights)
    assert not np.allclose(fit(4).weights, fit(5).weights)


def test_only_the_questions_asked_for_are_trained_on(features):
    matrix = design_matrix(features)
    nothing_useful = matrix.copy()
    held = features.conversations == "conversation-0"
    # Destroy the signal everywhere except in the conversation that is not trained on.
    nothing_useful[~features.rows_of(held)] = np.random.default_rng(0).standard_normal(
        nothing_useful[~features.rows_of(held)].shape
    )
    ranker = LearnedRanker().fit(nothing_useful, features.labels, features.starts, features.counts, ~held)
    assert np.abs(ranker.weights).max() < 0.5
