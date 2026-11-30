"""A small made-up benchmark for the tests: four conversations, a signal the ranker can learn.

Three extra columns say where a row comes from: the number of its conversation, the number of
its question, and the kind of its question. A test can name one of them as an input of the
ranker, and then read off the rows that reach the solver which conversations they came from.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ranker.data import TEXT_ONLY, WITH_SPEAKER, Features

COLUMNS = (
    "label",
    "model",
    "hashing",
    "bm25",
    "recency",
    "age_days",
    "position",
    "conversation_number",
    "question_number",
    "kind",
)


def make_features(
    conversations: int = 4,
    questions: int = 6,
    turns: int = 30,
    seed: int = 0,
    model_signal: float = 2.0,
    presentation: str = WITH_SPEAKER,
) -> Features:
    """Each question has one evidence turn. BM25 and the model both score it higher, with noise."""
    rng = np.random.default_rng(seed)
    rows, starts, counts, names, categories = [], [], [], [], []
    for conversation in range(conversations):
        for question in range(questions):
            evidence = rng.integers(turns)
            label = (np.arange(turns) == evidence).astype(float)
            model = rng.normal(0, 1, turns) + model_signal * label
            bm25 = np.abs(rng.normal(0, 1, turns)) + 2.5 * label
            hashing = 0.5 * bm25 + rng.normal(0, 0.5, turns)
            position = np.arange(turns) / (turns - 1)
            age = (1 - position) * 100
            # The last question of every conversation is a trick question; the others go through the four kinds.
            kind = 5 if question == questions - 1 else question % 4 + 1
            starts.append(len(rows) * turns)
            counts.append(turns)
            names.append(f"conversation-{conversation}")
            categories.append(kind)
            rows.append(
                np.column_stack(
                    [
                        label,
                        model,
                        hashing,
                        bm25,
                        0.5 ** (age / 30),
                        age,
                        position,
                        np.full(turns, conversation),
                        np.full(turns, len(rows)),
                        np.full(turns, kind),
                    ]
                )
            )
    return Features(
        columns=COLUMNS,
        values=np.vstack(rows),
        starts=np.array(starts),
        counts=np.array(counts),
        conversations=np.array(names),
        categories=np.array(categories),
        revision="made-up",
        presentation=presentation,
    )


@pytest.fixture
def features() -> Features:
    return make_features()


@pytest.fixture
def text_features() -> Features:
    """The same questions with a much weaker model, as bare text is in the real data."""
    return make_features(model_signal=0.5, presentation=TEXT_ONLY)


@pytest.fixture
def solver(monkeypatch):
    """Records the rows that reach the solver, and the rows each fitted ranker then scores.

    What a fit was given is the only thing that says what it could have learned from, so the
    tests of the held-out property look here and not at the arguments passed on the way.
    `fitted[i]` is the matrix of the i-th fit. `scored[j]` is the matrix of the j-th scoring,
    and `scored_by[j]` is what the ranker that did that scoring had been fitted on, whichever
    fit that was.
    """
    from ranker import rankers

    recorded = SimpleNamespace(fitted=[], scored=[], scored_by=[])
    given: dict[int, np.ndarray] = {}

    class Recording(rankers.LogisticRegression):
        def fit(self, X, y, *args, **kwargs):
            recorded.fitted.append(np.array(X))
            return super().fit(X, y, *args, **kwargs)

    fit, score = rankers.LearnedRanker.fit, rankers.LearnedRanker.score

    def recording_fit(self, *args, **kwargs):
        before = len(recorded.fitted)
        result = fit(self, *args, **kwargs)
        (given[id(self)],) = recorded.fitted[before:]
        return result

    def recording_score(self, matrix):
        recorded.scored.append(np.array(matrix))
        recorded.scored_by.append(given[id(self)])
        return score(self, matrix)

    monkeypatch.setattr(rankers, "LogisticRegression", Recording)
    monkeypatch.setattr(rankers.LearnedRanker, "fit", recording_fit)
    monkeypatch.setattr(rankers.LearnedRanker, "score", recording_score)
    return recorded
