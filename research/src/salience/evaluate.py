"""The evaluation: each conversation is scored by a classifier that never saw it.

Fixed before the first run: the folds are the conversations, the classifiers and what they see
are the constants in `classify`, and the regularisation is scikit-learn's default. No setting
is chosen on a score.

Two things are measured. How well a score ranks the turns (the area under the ROC curve and
the average precision), which needs no threshold. And what the app's gate is for: of the turns
worth remembering, how many get through, at what share of all turns sent on. For that every
learned classifier is given the threshold that passes the same share of turns as the app's
gate does, found on the conversations it was fitted on.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .classify import Classifier, design
from .data import Turns

#: Seeds for the shuffles of the checks. The fits themselves have no seed.
SEEDS = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class HeldOut:
    """What one classifier gave on conversations it did not see."""

    #: For each turn, the score from the classifier fitted without the turn's conversation.
    scores: np.ndarray
    #: For each turn, whether that score passes its fold's threshold.
    passes: np.ndarray
    #: The conversation left out in each fold.
    folds: np.ndarray


def shuffle_within_conversations(turns: Turns, rng: np.random.Generator) -> np.ndarray:
    """Each conversation keeps its number of cited turns, but they are moved to random turns."""
    shuffled = turns.labels.copy()
    for name in np.unique(turns.conversations):
        mine = turns.conversations == name
        shuffled[mine] = rng.permutation(shuffled[mine])
    return shuffled


def threshold_at_the_gates_cost(scores: np.ndarray, gate: np.ndarray) -> float:
    """The score above which as large a share of these turns lies as the app's gate lets through."""
    return float(np.quantile(scores, 1.0 - gate.mean()))


def held_out(
    turns: Turns,
    parts: tuple[str, ...],
    settings: Classifier | None = None,
    training_labels: Callable[[int], np.ndarray] | None = None,
) -> HeldOut:
    """Leave-one-conversation-out scores of a learned classifier.

    `training_labels`, for the checks, gives the labels to fit fold number `n` on. Whatever a
    classifier is fitted on, what it is measured against is decided by the caller.
    """
    settings = settings or Classifier()
    matrix = design(turns, parts)
    folds = np.unique(turns.conversations)
    scores = np.empty(len(turns))
    passes = np.zeros(len(turns), dtype=bool)
    for number, fold in enumerate(folds):
        test = turns.conversations == fold
        labels = turns.labels if training_labels is None else training_labels(number)
        classifier = replace(settings).fit(matrix, labels, ~test)
        threshold = threshold_at_the_gates_cost(classifier.score(matrix[~test]), turns.gate[~test])
        scores[test] = classifier.score(matrix[test])
        passes[test] = scores[test] >= threshold
    return HeldOut(scores, passes, folds)


def fitted_on_everything(turns: Turns, parts: tuple[str, ...]) -> tuple[Classifier, float]:
    """The classifier fitted on all conversations, and its threshold at the gate's cost.

    This is the one that would be used. It is not evaluated on anything: the held-out numbers
    are the estimate of how it does on a conversation it has not seen.
    """
    matrix = design(turns, parts)
    classifier = Classifier().fit(matrix, turns.labels, np.ones(len(turns), dtype=bool))
    return classifier, threshold_at_the_gates_cost(classifier.score(matrix), turns.gate)


def by_conversation(turns: Turns, measure: Callable[[np.ndarray], float]) -> np.ndarray:
    """One value per conversation: `measure` of the mask that selects its turns."""
    return np.array([measure(turns.conversations == name) for name in np.unique(turns.conversations)])


def auroc(turns: Turns, scores: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
    """Per conversation: the chance that a cited turn is scored above one that is not. 0.5 is no better than a coin."""
    truth = turns.labels if labels is None else labels
    return by_conversation(turns, lambda mine: float(roc_auc_score(truth[mine], scores[mine])))


def average_precision(turns: Turns, scores: np.ndarray) -> np.ndarray:
    """Per conversation: the average precision. A score that knows nothing gets the share of cited turns."""
    return by_conversation(
        turns, lambda mine: float(average_precision_score(turns.labels[mine], scores[mine]))
    )


def recall(turns: Turns, passes: np.ndarray) -> np.ndarray:
    """Per conversation: of the cited turns, the share that passes."""
    return by_conversation(turns, lambda mine: float(passes[mine & turns.labels].mean()))


def pass_rate(turns: Turns, passes: np.ndarray) -> np.ndarray:
    """Per conversation: of all turns, the share that passes. This is what the gate costs."""
    return by_conversation(turns, lambda mine: float(passes[mine].mean()))


def precision(turns: Turns, passes: np.ndarray) -> np.ndarray:
    """Per conversation: of the turns that pass, the share that is cited. Zero when none passes."""
    return by_conversation(
        turns, lambda mine: float(turns.labels[mine & passes].mean()) if (mine & passes).any() else 0.0
    )
