"""The evaluation: each conversation is scored by a ranker that never saw it.

The benchmark has ten conversations. For each one in turn, a ranker is fitted on the other
nine and scores the turns of the one left out. Put together, that gives every question a
score from a ranker trained without its conversation, and those are what is reported.

The folds are the conversations, and the cuts, the seeds and the ranker's settings are
constants. No setting of the ranker is chosen on the scores it gets.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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
    #: The conversation left out in each fold, in the order of `weights`.
    folds: np.ndarray
    #: For each seed and row, the held-out score. Kept only when asked for.
    scores: np.ndarray | None = None

    def answered(self, k: int) -> np.ndarray:
        """Per question, the share of seeds in which all its evidence was in the top k."""
        return (self.worst_ranks <= k).mean(axis=0)

    def weights_by_fold(self) -> np.ndarray:
        """For each fold, its weights averaged over the seeds."""
        return self.weights.mean(axis=0)


def shuffle_labels_within_questions(features: Features, rng: np.random.Generator) -> np.ndarray:
    """Each question keeps its number of evidence turns, but they are moved to random turns."""
    shuffled = features.labels.copy()
    for start, count in zip(features.starts, features.counts, strict=True):
        shuffled[start : start + count] = rng.permutation(shuffled[start : start + count])
    return shuffled


def held_out(
    features: Features,
    inputs: tuple[str, ...] = INPUTS,
    seeds: tuple[int, ...] = SEEDS,
    settings: LearnedRanker | None = None,
    train_on_shuffled_labels: bool = False,
    noise: bool = False,
    keep_scores: bool = False,
) -> HeldOut:
    """Leave-one-conversation-out scores of the learned ranker.

    Trick questions are left out of training and are not what the reported numbers are about,
    but they get scores like every other question. With `train_on_shuffled_labels`, every fit
    gets its own shuffle of the labels; scoring is always against the true ones.
    """
    settings = settings or LearnedRanker()
    labels = features.labels
    folds = np.unique(features.conversations)
    answerable = features.categories != TRICK_CATEGORY
    worst_ranks, weights, kept = [], [], []
    for seed in seeds:
        matrix = design_matrix(features, inputs, noise_seed=seed if noise else None)
        scores = np.empty(len(features.values))
        fold_weights = []
        for number, fold in enumerate(folds):
            test = features.conversations == fold
            training_labels = (
                shuffle_labels_within_questions(features, np.random.default_rng([seed, number]))
                if train_on_shuffled_labels
                else labels
            )
            ranker = replace(settings, seed=seed).fit(
                matrix, training_labels, features.starts, features.counts, ~test & answerable
            )
            rows = features.rows_of(test)
            scores[rows] = ranker.score(matrix[rows])
            fold_weights.append(ranker.weights)
        worst_ranks.append(worst_rank_of_evidence(scores, labels, features.starts, features.counts))
        weights.append(fold_weights)
        if keep_scores:
            kept.append(scores)
    return HeldOut(np.array(worst_ranks), np.array(weights), folds, np.array(kept) if keep_scores else None)


def _fit(features: Features, matrix: np.ndarray, questions: np.ndarray, seed: int) -> LearnedRanker:
    return LearnedRanker(seed=seed).fit(matrix, features.labels, features.starts, features.counts, questions)


def fit_on_everything(
    features: Features, inputs: tuple[str, ...] = INPUTS, seeds: tuple[int, ...] = SEEDS
) -> np.ndarray:
    """The weights from all ten conversations, averaged over the seeds.

    These are the weights one would use. They are not evaluated on anything: the held-out
    numbers are the estimate of how they do on a conversation they have not seen.
    """
    matrix = design_matrix(features, inputs)
    answerable = features.categories != TRICK_CATEGORY
    return np.mean([_fit(features, matrix, answerable, seed).weights for seed in seeds], axis=0)


def fit_on_each_conversation(
    features: Features, inputs: tuple[str, ...] = INPUTS, seeds: tuple[int, ...] = SEEDS
) -> np.ndarray:
    """For each conversation, the weights fitted on it alone, averaged over the seeds.

    Ten fits that share no data: how often they agree on the sign of a weight says more about
    its stability than fits that share eight conversations of nine.
    """
    matrix = design_matrix(features, inputs)
    answerable = features.categories != TRICK_CATEGORY
    return np.array(
        [
            np.mean(
                [
                    _fit(features, matrix, answerable & (features.conversations == name), seed).weights
                    for seed in seeds
                ],
                axis=0,
            )
            for name in np.unique(features.conversations)
        ]
    )


def in_sample(
    features: Features, inputs: tuple[str, ...] = INPUTS, seeds: tuple[int, ...] = SEEDS
) -> np.ndarray:
    """For each seed and question, the worst rank of its evidence when the ranker was fitted on everything.

    Not a result: the difference to the held-out ranks shows how much the ranker gains from
    having seen a conversation.
    """
    matrix = design_matrix(features, inputs)
    answerable = features.categories != TRICK_CATEGORY
    return np.array(
        [
            worst_rank_of_evidence(
                _fit(features, matrix, answerable, seed).score(matrix),
                features.labels,
                features.starts,
                features.counts,
            )
            for seed in seeds
        ]
    )
