import numpy as np
import pytest

from common.intervals import mean_interval
from ranker.metrics import (
    all_in_top,
    chance_all_in_top,
    cluster_interval,
    jackknife_interval,
    paired_difference,
    worst_rank_of_evidence,
)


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


def test_chance_is_what_a_random_order_gives():
    # One evidence turn among 10: 4 in 10. Two among 10: (4/10) * (3/9). Three in a top 2: impossible.
    chance = chance_all_in_top(np.array([1, 2, 3, 0]), np.array([10, 10, 10, 10]), 4)
    assert chance[:2] == pytest.approx([0.4, 0.4 * 3 / 9])
    assert chance_all_in_top(np.array([3]), np.array([10]), 2).tolist() == [0.0]
    assert chance[3] == 0.0
    # A top k larger than the conversation is the whole conversation: certain, not more than certain.
    assert chance_all_in_top(np.array([2, 1]), np.array([7, 3]), 10).tolist() == [1.0, 1.0]
    # And it is what shuffling gives: many random orders of one question with two evidence turns.
    rng = np.random.default_rng(0)
    labels = np.array([True, True] + [False] * 8)
    hits = [
        worst_rank_of_evidence(rng.random(10), labels, np.array([0]), np.array([10]))[0] <= 4
        for _ in range(4000)
    ]
    assert np.mean(hits) == pytest.approx(0.4 * 3 / 9, abs=0.02)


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


def test_the_interval_of_a_mean_is_the_textbook_one():
    interval = mean_interval(np.array([1.0, 2.0, 4.0, 7.0]))
    half = 3.182446305284263 * np.std([1.0, 2.0, 4.0, 7.0], ddof=1) / 2
    assert interval.mean == pytest.approx(3.5)
    assert (interval.low, interval.high) == pytest.approx((3.5 - half, 3.5 + half))
    assert np.isnan(mean_interval(np.array([2.0])).low)


def test_the_jackknife_interval_of_a_mean_is_the_usual_interval_of_a_mean():
    # For a plain mean the jackknife gives back the textbook standard error, which makes it checkable by hand.
    values = np.array([[1.0], [2.0], [4.0], [7.0]])
    leave_one_out = np.array([[np.delete(values[:, 0], index).mean()] for index in range(4)])
    low, high = jackknife_interval(values.mean(axis=0), leave_one_out)
    half = 3.182446305284263 * values[:, 0].std(ddof=1) / 2
    assert low[0] == pytest.approx(3.5 - half)
    assert high[0] == pytest.approx(3.5 + half)


def test_the_jackknife_interval_is_far_wider_than_the_spread_of_the_fits_it_comes_from():
    leave_one_out = np.array([[0.98], [1.00], [1.02], [1.00], [0.99], [1.01], [1.00], [1.03], [0.97], [1.00]])
    low, high = jackknife_interval(np.array([1.0]), leave_one_out)
    assert (high[0] - low[0]) > 3 * (leave_one_out.max() - leave_one_out.min())
