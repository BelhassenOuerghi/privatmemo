"""The evaluation: each conversation is scored by a classifier that never saw it.

Fixed before the first run: the folds are the conversations, the classifiers and what they see
are the constants in `classify`, and the regularisation is scikit-learn's default. No setting
is chosen on a score.

Two things are measured. How well a score ranks the turns (the area under the ROC curve and
the average precision), which needs no threshold. And what the app's gate is for: of the turns
worth remembering, how many get through, at what share of all turns sent on. For that every
learned classifier is given the threshold that passes the same share of turns as the app's
gate does, found on the conversations it was fitted on.

A third thing was added after the first results, and is reported as such: the same comparison
at other shares of turns passed. The hand-written score has few values and so few shares it
can be set to. For any other it needs an order among the turns it scores the same, and two are
tried: a random one, and the longer turn first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
from sklearn.metrics import roc_auc_score

from .classify import Classifier, design
from .data import Turns

#: Seeds for the shuffles of the checks. The fits themselves have no seed.
SEEDS = (1, 2, 3, 4, 5)
#: How many random orders of tied scores the average precision is averaged over.
TIE_DRAWS = 20


@dataclass(frozen=True)
class HeldOut:
    """What one classifier gave on conversations it did not see."""

    #: For each turn, the score from the classifier fitted without the turn's conversation.
    scores: np.ndarray
    #: For each turn, whether that score passes its fold's threshold at the cost of the app's gate.
    passes: np.ndarray
    #: The conversation left out in each fold.
    folds: np.ndarray
    #: The same for other shares of turns passed, by share.
    passes_at: dict[float, np.ndarray] = field(default_factory=dict)


def shuffle_within_conversations(turns: Turns, rng: np.random.Generator) -> np.ndarray:
    """Each conversation keeps its number of cited turns, but they are moved to random turns."""
    shuffled = turns.labels.copy()
    for name in np.unique(turns.conversations):
        mine = turns.conversations == name
        shuffled[mine] = rng.permutation(shuffled[mine])
    return shuffled


def threshold_for_share(scores: np.ndarray, share: float) -> float:
    """The score at or above which the given share of these turns lies.

    Turns with the same score pass or fail together, so a score with few values passes more
    than the share asked for. The learned scores have no ties to speak of.
    """
    return float(np.quantile(scores, 1.0 - share))


def threshold_at_the_gates_cost(scores: np.ndarray, gate: np.ndarray) -> float:
    """The score at or above which as large a share of these turns lies as the app's gate lets through."""
    return threshold_for_share(scores, float(gate.mean()))


def held_out(
    turns: Turns,
    parts: tuple[str, ...],
    settings: Classifier | None = None,
    training_labels: Callable[[int], np.ndarray] | None = None,
    shares: tuple[float, ...] = (),
) -> HeldOut:
    """Leave-one-conversation-out scores of a learned classifier.

    Every threshold comes from the conversations the classifier was fitted on. The share it
    then passes on the conversation left out is close to the one asked for, not equal to it.

    `training_labels`, for the checks, gives the labels to fit fold number `n` on. Whatever a
    classifier is fitted on, what it is measured against is decided by the caller.
    """
    settings = settings or Classifier()
    matrix = design(turns, parts)
    folds = np.unique(turns.conversations)
    scores = np.empty(len(turns))
    passes = np.zeros(len(turns), dtype=bool)
    passes_at = {share: np.zeros(len(turns), dtype=bool) for share in shares}
    for number, fold in enumerate(folds):
        test = turns.conversations == fold
        labels = turns.labels if training_labels is None else training_labels(number)
        classifier = replace(settings).fit(matrix, labels, ~test)
        seen = classifier.score(matrix[~test])
        scores[test] = classifier.score(matrix[test])
        passes[test] = scores[test] >= threshold_at_the_gates_cost(seen, turns.gate[~test])
        for share in shares:
            passes_at[share][test] = scores[test] >= threshold_for_share(seen, share)
    return HeldOut(scores, passes, folds, passes_at)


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
    """Per conversation: the chance that a cited turn is scored above one that is not.

    0.5 is no better than a coin. Two turns with the same score count as half a win.
    """
    truth = turns.labels if labels is None else labels
    return by_conversation(turns, lambda mine: float(roc_auc_score(truth[mine], scores[mine])))


def average_precision(turns: Turns, scores: np.ndarray, draws: int = TIE_DRAWS, seed: int = 0) -> np.ndarray:
    """Per conversation: the average precision. A score that knows nothing gets the share of cited turns.

    Turns with the same score are put in a random order, and the result is averaged over
    `draws` such orders. Counting a block of ties as one step would hold a score with few
    values to a harder standard than the area under the ROC curve does.
    """
    rng = np.random.default_rng(seed)

    def one(mine: np.ndarray) -> float:
        labels, values = turns.labels[mine], scores[mine]
        results = []
        for _ in range(draws):
            order = np.lexsort((rng.random(len(values)), -values))
            hits = labels[order]
            precision_at = np.cumsum(hits) / np.arange(1, len(hits) + 1)
            results.append(precision_at[hits].mean())
        return float(np.mean(results))

    return by_conversation(turns, one)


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


def expected_recall_of_the_top(labels: np.ndarray, scores: np.ndarray, count: int) -> float:
    """Of the cited turns, the share among the `count` highest-scored, with ties in a random order.

    Whole blocks of equal scores pass from the top down while they fit. Of the block that does
    not fit, the turns that pass are drawn at random, so its cited turns pass in proportion.
    """
    if not labels.any():
        return float("nan")
    hits, left = 0.0, float(count)
    for value in np.unique(scores)[::-1]:
        block = scores == value
        size, cited = int(block.sum()), int(labels[block].sum())
        if left >= size:
            hits, left = hits + cited, left - size
        else:
            hits += left * cited / size
            break
    return hits / labels.sum()


def with_ties_ordered_by(scores: np.ndarray, order: np.ndarray) -> np.ndarray:
    """The ranking of `scores`, with the turns it scores the same put in the order of `order`, highest first.

    Turns that are the same in both stay tied.
    """
    first = np.unique(scores, return_inverse=True)[1]
    second = np.unique(order, return_inverse=True)[1]
    return first * (second.max() + 1.0) + second


def recall_at_the_same_number(turns: Turns, scores: np.ndarray, passes: np.ndarray) -> np.ndarray:
    """Per conversation: the recall `scores` would have if it passed as many turns there as `passes` does."""
    return by_conversation(
        turns,
        lambda mine: expected_recall_of_the_top(turns.labels[mine], scores[mine], int(passes[mine].sum())),
    )
