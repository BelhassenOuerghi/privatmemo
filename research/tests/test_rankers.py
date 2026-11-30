import numpy as np
import pytest

from ranker.rankers import (
    FUSION,
    INPUTS,
    SUM,
    LearnedRanker,
    baselines,
    design_matrix,
    hand_set,
    reciprocal_rank_fusion,
    scores_added,
    training_rows,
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


def order_of(scores: np.ndarray) -> list[int]:
    return np.argsort(-scores, kind="stable").tolist()


def test_rank_fusion_adds_the_reciprocal_ranks():
    # Turn 0 is first in both rankings, turn 2 last in both.
    first, second = np.array([3.0, 2.0, 1.0]), np.array([9.0, 5.0, 1.0])
    assert order_of(reciprocal_rank_fusion(first, second, np.array([0]), np.array([3]))) == [0, 1, 2]


def test_a_tie_in_the_fusion_goes_to_the_turn_the_first_ranking_prefers_as_in_the_benchmark():
    # The first ranking is 2, 1, 0 and the second 0, 1, 2: turns 0 and 2 get the same fused score.
    first, second = np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])
    fused = reciprocal_rank_fusion(first, second, np.array([0]), np.array([3]))
    # Turn 2 leads because the first ranking has it first. Going by the earlier turn would give 0, 2, 1.
    assert order_of(fused) == [2, 0, 1]
    # With the rankings swapped the tie goes the other way.
    assert order_of(reciprocal_rank_fusion(second, first, np.array([0]), np.array([3]))) == [0, 2, 1]


def fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """A line-by-line port of `fuse` in apps/web/benchmark/retrievers.ts."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, turn in enumerate(ranking):
            scores[turn] = scores.get(turn, 0) + 1 / (k + position + 1)
    order = {turn: position for position, turn in enumerate(rankings[0])}
    return sorted(scores, key=lambda turn: (-scores[turn], order[turn]))


def test_rank_fusion_gives_the_order_of_the_benchmarks_own_function_on_scores_full_of_ties():
    rng = np.random.default_rng(3)
    for turns in (2, 5, 17, 60):
        for _ in range(40):
            # Few distinct values, so that there are ties within each ranking and between the fused scores.
            first, second = rng.integers(0, 4, turns).astype(float), rng.integers(0, 4, turns).astype(float)
            fused = reciprocal_rank_fusion(first, second, np.array([0]), np.array([turns]))
            assert order_of(fused) == fuse([order_of(first), order_of(second)])


def test_rank_fusion_is_done_inside_each_question():
    first = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0])
    second = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0])
    fused = reciprocal_rank_fusion(first, second, np.array([0, 3]), np.array([3, 3]))
    assert order_of(fused[:3]) == [2, 1, 0]
    assert order_of(fused[3:]) == [0, 1, 2]


def test_the_hand_set_formula_is_the_apps(features):
    scores = hand_set(features)
    relevance = np.maximum(0, features.column("model"))
    assert scores == pytest.approx(0.5 * relevance + 0.2 * features.column("recency") + 0.3 * 0.5)


def test_adding_the_scores_fits_nothing(features):
    z = lambda name: within_question_z(features.column(name), features.starts, features.counts)  # noqa: E731
    assert scores_added(features) == pytest.approx(z("bm25") + z("model"))


def test_the_baselines_are_one_score_per_row(features):
    scores = baselines(features)
    assert {FUSION, SUM} <= set(scores)
    for name, values in scores.items():
        assert values.shape == (len(features.values),), name


def test_the_design_matrix_has_one_column_per_input_and_optionally_one_of_noise(features):
    assert design_matrix(features).shape == (len(features.values), len(INPUTS))
    with_noise = design_matrix(features, noise_seed=3)
    assert with_noise.shape[1] == len(INPUTS) + 1
    assert design_matrix(features, noise_seed=3)[:, -1] == pytest.approx(with_noise[:, -1])
    # Recency is passed through as it is; the similarity scores are standardised.
    assert design_matrix(features)[:, INPUTS.index("recency")] == pytest.approx(features.column("recency"))


def test_training_rows_are_all_the_evidence_and_a_sample_of_the_rest_of_the_selected_questions(features):
    selected = np.zeros(len(features), dtype=bool)
    selected[[0, 3, 7]] = True
    rows = training_rows(
        features.labels, features.starts, features.counts, selected, 5, np.random.default_rng(1)
    )
    questions = features.column("question_number")[rows]
    assert set(questions) == {0, 3, 7}
    assert len(set(rows)) == len(rows)
    for question in (0, 3, 7):
        mine = rows[questions == question]
        assert features.labels[mine].sum() == 1  # the made-up data has one evidence turn per question
        assert (~features.labels[mine]).sum() == 5
    # More negatives than there are: all of them, once.
    everything = training_rows(
        features.labels, features.starts, features.counts, selected, 1000, np.random.default_rng(1)
    )
    assert len(everything) == 3 * 30


def test_a_fit_is_given_the_rows_of_the_selected_questions_and_no_others(features, solver):
    matrix = design_matrix(features, ("bm25", "model", "question_number"))
    selected = np.zeros(len(features), dtype=bool)
    selected[[2, 5, 11, 20]] = True
    LearnedRanker().fit(matrix, features.labels, features.starts, features.counts, selected)
    (given,) = solver.fitted
    assert set(given[:, 2]) == {2, 5, 11, 20}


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
