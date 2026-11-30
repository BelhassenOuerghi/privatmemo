"""Ways of turning the scores of a turn into one number to rank by.

The baselines are the methods of the benchmark, recomputed from the exported scores. One of
them is the unlearned counterpart of the ranker: the standardised scores of BM25 and the
sentence model added up, with no fitting. The learned ranker is a logistic regression on the same scores:
it learns how much to trust each of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import Features

#: The app's hand-set weights for relevance, recency and importance.
HAND_SET = {"relevance": 0.5, "recency": 0.2, "importance": 0.3}
#: Raw turns have no importance, so every turn gets the same value, as in the benchmark.
CONSTANT_IMPORTANCE = 0.5

BM25 = "BM25"
MODEL = "Sentence model"
HASHING = "Word hashing"
HAND_SET_NAME = "Sentence model, with recency (hand-set weights)"
FUSION = "BM25 + sentence model (rank fusion)"
SUM = "BM25 + sentence model (scores added, no learning)"


def within_question_z(values: np.ndarray, starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Standardises one score within each question: mean 0 and standard deviation 1 over its turns.

    A raw BM25 score depends on how long the question is, and a raw cosine on the embedder.
    Within a question only the order and the gaps matter, and this puts every score on that
    footing without looking at any label.
    """
    sums = np.add.reduceat(values, starts)
    means = sums / counts
    squares = np.add.reduceat(values**2, starts) / counts - means**2
    spread = np.sqrt(np.maximum(squares, 0.0))
    spread[spread == 0] = 1.0
    return (values - np.repeat(means, counts)) / np.repeat(spread, counts)


def reciprocal_rank_fusion(
    first: np.ndarray, second: np.ndarray, starts: np.ndarray, counts: np.ndarray, k: int = 60
) -> np.ndarray:
    """The benchmark's fusion: 1 / (k + rank) summed over two rankings, per question.

    Two turns often get the same fused score: one is third and ninth, the other ninth and
    third. The benchmark then prefers the turn that the first ranking places higher, and so
    does this. What is returned is therefore not the fused score but the turn's place in the
    fused order, negated, so that it can be ranked by like any score and has no ties.
    """
    fused = np.empty_like(first, dtype=np.float64)
    for start, count in zip(starts, counts, strict=True):
        total = np.zeros(count)
        ranks = []
        for scores in (first[start : start + count], second[start : start + count]):
            order = np.argsort(-scores, kind="stable")
            rank = np.empty(count)
            rank[order] = np.arange(1, count + 1)
            ranks.append(rank)
            total += 1.0 / (k + rank)
        # Highest fused score first; among equals, the turn the first ranking places higher.
        order = np.lexsort((ranks[0], -total))
        place = np.empty(count)
        place[order] = np.arange(count)
        fused[start : start + count] = -place
    return fused


def hand_set(features: Features) -> np.ndarray:
    """The app's own formula on raw turns: relevance from the model, the engine's recency, constant importance."""
    relevance = np.maximum(0.0, features.column("model"))
    return (
        HAND_SET["relevance"] * relevance
        + HAND_SET["recency"] * features.column("recency")
        + HAND_SET["importance"] * CONSTANT_IMPORTANCE
    )


def scores_added(features: Features, names: tuple[str, ...] = ("bm25", "model")) -> np.ndarray:
    """Each score standardised within the question, then added with equal weights. Nothing is fitted."""
    return sum(within_question_z(features.column(name), features.starts, features.counts) for name in names)


def baselines(features: Features) -> dict[str, np.ndarray]:
    """The methods that need no fitting, by name, as one score per row."""
    bm25, model = features.column("bm25"), features.column("model")
    return {
        BM25: bm25,
        MODEL: model,
        HASHING: features.column("hashing"),
        HAND_SET_NAME: hand_set(features),
        FUSION: reciprocal_rank_fusion(bm25, model, features.starts, features.counts),
        SUM: scores_added(features),
    }


#: The scores the ranker may combine. All but recency are standardised within the question.
INPUTS = ("bm25", "model", "hashing", "recency")
#: The inputs the app's own formula has for a raw turn (importance is the same for all of them).
APP_INPUTS = ("model", "recency")
STANDARDISED = ("bm25", "model", "hashing")


def design_matrix(
    features: Features, inputs: tuple[str, ...] = INPUTS, noise_seed: int | None = None
) -> np.ndarray:
    """One column per input. With `noise_seed`, a last column of pure noise is added (a negative control)."""
    columns = [
        within_question_z(features.column(name), features.starts, features.counts)
        if name in STANDARDISED
        else features.column(name)
        for name in inputs
    ]
    if noise_seed is not None:
        columns.append(np.random.default_rng(noise_seed).standard_normal(len(features.values)))
    return np.column_stack(columns)


def training_rows(
    labels: np.ndarray,
    starts: np.ndarray,
    counts: np.ndarray,
    questions: np.ndarray,
    negatives_per_question: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """The rows a ranker is fitted on: for each selected question, its evidence turns and a sample of the others."""
    chosen: list[np.ndarray] = []
    for start, count in zip(starts[questions], counts[questions], strict=True):
        segment = np.arange(start, start + count)
        positive = segment[labels[start : start + count]]
        negative = segment[~labels[start : start + count]]
        take = min(negatives_per_question, negative.size)
        chosen.extend((positive, rng.choice(negative, size=take, replace=False)))
    return np.concatenate(chosen)


@dataclass
class LearnedRanker:
    """Logistic regression on the scores of a turn: does this turn hold the answer?

    There are about six hundred turns per question and one or two of them hold the answer,
    so the turns that do not are sampled: `negatives_per_question` of them per question,
    drawn with `seed`. The two settings are scikit-learn's default regularisation and a
    round number of negatives; neither was chosen on a result. The solver runs until the
    weights have converged, so that they do not depend on where it happens to stop.
    """

    negatives_per_question: int = 20
    regularisation: float = 1.0
    seed: int = 1
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    intercept: float = 0.0

    def fit(
        self,
        matrix: np.ndarray,
        labels: np.ndarray,
        starts: np.ndarray,
        counts: np.ndarray,
        questions: np.ndarray,
    ) -> LearnedRanker:
        """Fits on the rows of the questions selected by the mask `questions`, and on no others."""
        rows = training_rows(
            labels, starts, counts, questions, self.negatives_per_question, np.random.default_rng(self.seed)
        )
        model = LogisticRegression(C=self.regularisation, solver="lbfgs", tol=1e-10, max_iter=10_000)
        model.fit(matrix[rows], labels[rows])
        self.weights = model.coef_[0].copy()
        self.intercept = float(model.intercept_[0])
        return self

    def score(self, matrix: np.ndarray) -> np.ndarray:
        """A turn's score: the weighted sum of its inputs. Only the order within a question matters."""
        return matrix @ self.weights + self.intercept
