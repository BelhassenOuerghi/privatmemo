import numpy as np
import pytest

from ranker.metrics import all_in_top, cluster_interval, paired_difference, worst_rank_of_evidence


def test_worst_rank_is_the_rank_of_the_last_evidence_turn():
    # Two questions of three turns each.
    scores = np.array([0.9, 0.1, 0.5, 0.2, 0.8, 0.3])
    labels = np.array([True, False, True, False, False, True])
    worst = worst_rank_of_evidence(scores, labels, np.array([0, 3]), np.array([3, 3]))
    # Question 1: evidence at ranks 1 and 2. Question 2: evidence at rank 2.
    assert worst.tolist() == [2, 2]
    assert all_in_top(worst, 1).tolist() == [0.0, 0.0]
    assert all_in_top(worst, 2).tolist() == [1.0, 1.0]


def test_ties_go_to_the_earlier_turn_as_in_the_benchmark():
    scores = np.array([0.5, 0.5, 0.5])
    starts, counts = np.array([0]), np.array([3])
    assert worst_rank_of_evidence(scores, np.array([True, False, False]), starts, counts).tolist() == [1]
    assert worst_rank_of_evidence(scores, np.array([False, False, True]), starts, counts).tolist() == [3]


def test_a_question_without_evidence_is_never_answered():
    worst = worst_rank_of_evidence(
        np.array([0.3, 0.2]), np.array([False, False]), np.array([0]), np.array([2])
    )
    assert all_in_top(worst, 2).tolist() == [0.0]


def test_interval_matches_a_hand_computation_and_the_typescript_one():
    # The same numbers as the benchmark's own test: three conversations of four questions.
    values = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0], dtype=float)
    groups = np.repeat(["a", "b", "c"], 4)
    interval = cluster_interval(values, groups)
    half = 4.302652729911275 * np.sqrt(((3 / 2) * (2 / 3)) / 144)
    assert interval.mean == pytest.approx(7 / 12)
    assert interval.low == pytest.approx(7 / 12 - half)
    assert interval.high == pytest.approx(7 / 12 + half)


def test_interval_is_wide_when_answers_go_together_within_a_conversation():
    groups = np.repeat([f"c{i}" for i in range(6)], 10)
    clustered = np.repeat([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 10)
    spread = np.tile([1.0, 0.0], 30)
    wide, narrow = cluster_interval(clustered, groups), cluster_interval(spread, groups)
    assert wide.mean == narrow.mean == 0.5
    assert wide.high - wide.low > 0.8
    assert narrow.high - narrow.low == pytest.approx(0)


def test_no_interval_from_a_single_conversation():
    interval = cluster_interval(np.array([1.0, 0.0, 1.0]), np.array(["only"] * 3))
    assert interval.mean == pytest.approx(2 / 3)
    assert np.isnan(interval.low) and np.isnan(interval.high)


def test_a_difference_every_conversation_agrees_on_is_established():
    groups = np.repeat(["a", "b", "c"], 3)
    b = np.array([1, 0, 0] * 3, dtype=float)
    a = np.array([1, 1, 0] * 3, dtype=float)
    difference = paired_difference(a, b, groups)
    assert difference.mean == pytest.approx(1 / 3)
    assert difference.excludes_zero()


def test_a_difference_the_conversations_disagree_on_is_not():
    groups = np.repeat(["a", "b", "c"], 2)
    difference = paired_difference(np.array([1, 1, 0, 1, 0, 1.0]), np.array([0, 0, 1, 1, 1, 1.0]), groups)
    assert difference.mean == pytest.approx(0)
    assert not difference.excludes_zero()
