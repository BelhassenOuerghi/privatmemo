"""Ways of turning the scores of a turn into one number to rank by.

The baselines are the methods of the benchmark, recomputed from the exported scores. The
learned ranker is a logistic regression on those same scores: it learns how much to trust
each of them.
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
    """The benchmark's fusion: 1 / (k + rank) summed over two rankings, per question."""
    fused = np.empty_like(first)
    for start, count in zip(starts, counts, strict=True):
        total = np.zeros(count)
        for scores in (first[start : start + count], second[start : start + count]):
            order = np.argsort(-scores, kind="stable")
            rank = np.empty(count)
            rank[order] = np.arange(1, count + 1)
            total += 1.0 / (k + rank)
        fused[start : start + count] = total
    return fused


def hand_set(features: Features) -> np.ndarray:
    """The app's own formula on raw turns: relevance from the model, the engine's recency, constant importance."""
    relevance = np.maximum(0.0, features.column("model"))
    return (
        HAND_SET["relevance"] * relevance
        + HAND_SET["recency"] * features.column("recency")
        + HAND_SET["importance"] * CONSTANT_IMPORTANCE
    )


def baselines(features: Features) -> dict[str, np.ndarray]:
    """The benchmark's methods, by name, as one score per row."""
    bm25, model = features.column("bm25"), features.column("model")
    return {
        "BM25": bm25,
        "Sentence model": model,
        "Word hashing": features.column("hashing"),
        "Sentence model, with recency (hand-set weights)": hand_set(features),
        "BM25 + sentence model (rank fusion)": reciprocal_rank_fusion(
            bm25, model, features.starts, features.counts
        ),
    }


#: The scores the ranker may combine. All but recency are standardised within the question.
INPUTS = ("bm25", "model", "hashing", "recency")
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


@dataclass
class LearnedRanker:
    """Logistic regression on the scores of a turn: does this turn hold the answer?

    There are about six hundred turns per question and one or two of them hold the answer,
    so the turns that do not are sampled: `negatives_per_question` of them per question,
    drawn with `seed`. Nothing here is tuned on the evaluation data; the values are defaults.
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
        """Fits on the rows of the questions selected by the mask `questions`."""
        rng = np.random.default_rng(self.seed)
        chosen: list[np.ndarray] = []
        for start, count in zip(starts[questions], counts[questions], strict=True):
            segment = np.arange(start, start + count)
            positive = segment[labels[start : start + count]]
            negative = segment[~labels[start : start + count]]
            take = min(self.negatives_per_question, negative.size)
            chosen.extend((positive, rng.choice(negative, size=take, replace=False)))
        rows = np.concatenate(chosen)
        model = LogisticRegression(C=self.regularisation, solver="lbfgs", max_iter=1000)
        model.fit(matrix[rows], labels[rows])
        self.weights = model.coef_[0].copy()
        self.intercept = float(model.intercept_[0])
        return self

    def score(self, matrix: np.ndarray) -> np.ndarray:
        """A turn's score: the weighted sum of its inputs. Only the order within a question matters."""
        return matrix @ self.weights + self.intercept
