"""What is measured, and how sure the measurement is.

These mirror `apps/web/benchmark/metrics.ts`, so that a number here and a number in the
benchmark's results mean the same thing. A test checks that the two agree on the baselines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def worst_rank_of_evidence(
    scores: np.ndarray, labels: np.ndarray, starts: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """For each question, the rank (from 1) of its worst-placed evidence turn.

    A question is answered at k when this is at most k: all its evidence is in the top k.
    Ties go to the earlier turn, as in the benchmark.
    """
    worst = np.empty(len(starts), dtype=np.int64)
    for index, (start, count) in enumerate(zip(starts, counts, strict=True)):
        segment = scores[start : start + count]
        positive = np.flatnonzero(labels[start : start + count])
        # Stable sort on the negated scores: highest first, earlier turn first among equals.
        order = np.argsort(-segment, kind="stable")
        rank = np.empty(count, dtype=np.int64)
        rank[order] = np.arange(1, count + 1)
        worst[index] = rank[positive].max() if positive.size else count + 1
    return worst


def all_in_top(worst_rank: np.ndarray, k: int) -> np.ndarray:
    """1.0 for each question whose evidence is all in the top k, else 0.0."""
    return (worst_rank <= k).astype(np.float64)


def chance_all_in_top(evidence: np.ndarray, counts: np.ndarray, k: int) -> np.ndarray:
    """For each question, the probability that a random order puts all its evidence in the top k.

    With m evidence turns among n: k/n times (k-1)/(n-1) and so on, m factors. A question
    without evidence cannot be answered.
    """
    chance = np.empty(len(counts), dtype=np.float64)
    for index, (m, n) in enumerate(zip(evidence, counts, strict=True)):
        steps = np.arange(m)
        # A top k larger than the conversation is the whole conversation.
        chance[index] = np.prod(np.clip(min(k, n) - steps, 0, None) / (n - steps)) if m > 0 else 0.0
    return chance


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0


def cluster_interval(values: np.ndarray, groups: np.ndarray, level: float = 0.95) -> Interval:
    """A confidence interval for the mean of `values` that takes the groups as the units.

    Questions about one conversation succeed or fail together, so the conversations are the
    units, not the questions. The mean is a ratio of sums over conversations, its variance
    comes from how the conversations differ from it (the linearised estimator), and the
    interval uses Student's t with one degree of freedom fewer than there are conversations.
    """
    names = np.unique(groups)
    sums = np.array([values[groups == name].sum() for name in names])
    sizes = np.array([(groups == name).sum() for name in names], dtype=np.float64)
    total = sizes.sum()
    mean = float(sums.sum() / total)
    if len(names) < 2:
        return Interval(mean, float("nan"), float("nan"))
    squares = float(((sums - mean * sizes) ** 2).sum())
    variance = (len(names) / (len(names) - 1)) * squares / total**2
    half = float(stats.t.ppf(0.5 + level / 2, len(names) - 1)) * variance**0.5
    return Interval(mean, mean - half, mean + half)


def paired_difference(a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> Interval:
    """The same interval for the difference of two methods on the same questions."""
    return cluster_interval(a - b, groups)


def mean_interval(values: np.ndarray, level: float = 0.95) -> Interval:
    """The usual interval for a mean, with each value one unit: Student's t on the standard error."""
    n = len(values)
    mean = float(np.mean(values))
    if n < 2:
        return Interval(mean, float("nan"), float("nan"))
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * float(np.std(values, ddof=1)) / n**0.5
    return Interval(mean, mean - half, mean + half)


def jackknife_interval(
    estimate: np.ndarray, leave_one_out: np.ndarray, level: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """An interval for each fitted weight, from the fits that each leave one conversation out.

    `leave_one_out` has one row per conversation left out. Those fits share all but one of
    their conversations, so their spread is far smaller than the uncertainty of the weight;
    the jackknife scales it up by the number of conversations minus one. The interval is
    centred on `estimate`, the fit on all conversations.
    """
    n = len(leave_one_out)
    spread = ((leave_one_out - leave_one_out.mean(axis=0)) ** 2).sum(axis=0)
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * np.sqrt((n - 1) / n * spread)
    return estimate - half, estimate + half
