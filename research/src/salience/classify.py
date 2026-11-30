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

    The inputs are used as they are. A sentence vector has length 1, so each of its 384
    coordinates is small, and a given strength of regularisation holds its weights back more
    than it would the weight of a larger input. `standardise` puts every input on the same
    footing first, with the mean and spread of the rows fitted on. It is off in everything
    that was fixed before the first run, and on in one row of the settings tried afterwards.
    """

    regularisation: float = 1.0
    standardise: bool = False
    weights: np.ndarray = field(default_factory=lambda: np.zeros(0))
    intercept: float = 0.0
    centre: np.ndarray = field(default_factory=lambda: np.zeros(0))
    spread: np.ndarray = field(default_factory=lambda: np.ones(0))

    def _scaled(self, matrix: np.ndarray) -> np.ndarray:
        return (matrix - self.centre) / self.spread if self.standardise else matrix

    def fit(self, matrix: np.ndarray, labels: np.ndarray, rows: np.ndarray) -> Classifier:
        """Fits on the rows selected by the mask `rows`, and on no others."""
        if self.standardise:
            self.centre = matrix[rows].mean(axis=0)
            spread = matrix[rows].std(axis=0)
            self.spread = np.where(spread == 0, 1.0, spread)
        model = LogisticRegression(C=self.regularisation, solver="lbfgs", tol=1e-10, max_iter=10_000)
        model.fit(self._scaled(matrix[rows]), labels[rows])
        self.weights = model.coef_[0].copy()
        self.intercept = float(model.intercept_[0])
        return self

    def score(self, matrix: np.ndarray) -> np.ndarray:
        """The log-odds that a text is worth remembering. Higher is more likely."""
        return self._scaled(matrix) @ self.weights + self.intercept
