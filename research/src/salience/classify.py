"""The classifiers that are compared, and what each of them sees.

All of them answer one question about a piece of text: is something in it worth remembering?
The app answers it with a hand-written score. The learned ones are logistic regressions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LogisticRegression

from .data import Turns

HAND_WRITTEN = "The app's hand-written score"
LENGTH = "Length only"
HASHING = "Word hashing vector"
MODEL = "Sentence model vector"
MODEL_AND_LENGTH = "Sentence model vector and length"

#: What each learned classifier sees: vectors of the text by name, and `length`.
INPUTS: dict[str, tuple[str, ...]] = {
    LENGTH: ("length",),
    HASHING: ("hashing",),
    MODEL: ("model",),
    MODEL_AND_LENGTH: ("model", "length"),
}
#: The one that is a candidate for the app. It needs nothing the app does not already compute
#: for every message, and it was named before any result was seen.
CANDIDATE = MODEL


def design(turns: Turns, parts: tuple[str, ...]) -> np.ndarray:
    """One row per turn, with the named parts side by side. `length` is the logarithm of the word count."""
    columns = [np.log1p(turns.words)[:, None] if part == "length" else turns.vectors[part] for part in parts]
    return np.hstack(columns)


@dataclass
class Classifier:
    """Logistic regression with scikit-learn's default regularisation, run to convergence.

    Nothing is sampled, so a fit has no seed: the same rows give the same weights.
    """

    regularisation: float = 1.0
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    intercept: float = 0.0

    def fit(self, matrix: np.ndarray, labels: np.ndarray, rows: np.ndarray) -> Classifier:
        """Fits on the rows selected by the mask `rows`, and on no others."""
        model = LogisticRegression(C=self.regularisation, solver="lbfgs", tol=1e-10, max_iter=10_000)
        model.fit(matrix[rows], labels[rows])
        self.weights = model.coef_[0].copy()
        self.intercept = float(model.intercept_[0])
        return self

    def score(self, matrix: np.ndarray) -> np.ndarray:
        """The log-odds that a text is worth remembering. Higher is more likely."""
        return matrix @ self.weights + self.intercept
