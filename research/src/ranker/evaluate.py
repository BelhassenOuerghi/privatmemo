"""The evaluation: each conversation is scored by a ranker that never saw it.

The benchmark has ten conversations. For each one in turn, a ranker is fitted on the other
nine and scores the turns of the one left out. Put together, that gives every question a
score from a ranker trained without its conversation, and those are what is reported.

This is fixed before any model is looked at: the folds are the conversations, the cuts and
the seeds are constants here, and no setting of the ranker is chosen on the scores it gets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Features
from .metrics import worst_rank_of_evidence
from .rankers import INPUTS, LearnedRanker, design_matrix

#: The cuts reported, as in the benchmark. The app itself takes the top 4.
CUTS = (1, 4, 10, 20, 50)
#: Seeds for the sampling of negatives. Results are averaged over them.
SEEDS = (1, 2, 3, 4, 5)
#: The dataset's fifth kind of question asks about something that did not happen.
TRICK_CATEGORY = 5


@dataclass(frozen=True)
class HeldOut:
    """What one configuration of the ranker achieved on conversations it did not see."""

    #: For each seed and question: the rank of its worst-placed evidence turn.
    worst_ranks: np.ndarray
    #: For each seed and fold: the fitted weights, in the order of the inputs.
    weights: np.ndarray

    def answered(self, k: int) -> np.ndarray:
        """Per question, the share of seeds in which all its evidence was in the top k."""
        return (self.worst_ranks <= k).mean(axis=0)


def shuffle_labels_within_questions(features: Features, seed: int) -> np.ndarray:
    """A negative control: each question keeps its number of evidence turns, but they are moved at random."""
    rng = np.random.default_rng(seed)
    shuffled = features.labels.copy()
    for start, count in zip(features.starts, features.counts, strict=True):
        shuffled[start : start + count] = rng.permutation(shuffled[start : start + count])
    return shuffled


def held_out(
    features: Features,
    inputs: tuple[str, ...] = INPUTS,
    seeds: tuple[int, ...] = SEEDS,
    shuffled_labels: bool = False,
    noise: bool = False,
) -> HeldOut:
    """Leave-one-conversation-out scores of the learned ranker.

    Trick questions are left out of training and are not what the reported numbers are about,
    but they get scores like every other question.
    """
    labels = features.labels
    folds = np.unique(features.conversations)
    answerable = features.categories != TRICK_CATEGORY
    worst_ranks, weights = [], []
    for seed in seeds:
        matrix = design_matrix(features, inputs, noise_seed=seed if noise else None)
        training_labels = shuffle_labels_within_questions(features, seed) if shuffled_labels else labels
        scores = np.empty(len(features.values))
        fold_weights = []
        for fold in folds:
            test = features.conversations == fold
            ranker = LearnedRanker(seed=seed).fit(
                matrix, training_labels, features.starts, features.counts, ~test & answerable
            )
            rows = features.rows_of(test)
            scores[rows] = ranker.score(matrix[rows])
            fold_weights.append(ranker.weights)
        # Always scored against the true labels, whatever the ranker was trained on.
        worst_ranks.append(worst_rank_of_evidence(scores, labels, features.starts, features.counts))
        weights.append(fold_weights)
    return HeldOut(np.array(worst_ranks), np.array(weights))


def fit_on_everything(
    features: Features, inputs: tuple[str, ...] = INPUTS, seeds: tuple[int, ...] = SEEDS
) -> np.ndarray:
    """The weights from all ten conversations, averaged over the seeds.

    These are the weights one would use. They are not evaluated on anything: the held-out
    numbers above are the estimate of how they do on a conversation they have not seen.
    """
    matrix = design_matrix(features, inputs)
    answerable = features.categories != TRICK_CATEGORY
    fitted = [
        LearnedRanker(seed=seed)
        .fit(matrix, features.labels, features.starts, features.counts, answerable)
        .weights
        for seed in seeds
    ]
    return np.mean(fitted, axis=0)
