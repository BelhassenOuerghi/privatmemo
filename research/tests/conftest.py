"""A small made-up benchmark for the tests: four conversations, a signal the ranker can learn."""

from __future__ import annotations

import numpy as np
import pytest

from ranker.data import Features

COLUMNS = ("label", "model", "hashing", "bm25", "recency", "age_days", "position")


def make_features(conversations: int = 4, questions: int = 6, turns: int = 30, seed: int = 0) -> Features:
    """Each question has one evidence turn. BM25 and the model both score it higher, with noise."""
    rng = np.random.default_rng(seed)
    rows, starts, counts, names, categories = [], [], [], [], []
    for conversation in range(conversations):
        for question in range(questions):
            evidence = rng.integers(turns)
            label = (np.arange(turns) == evidence).astype(float)
            model = rng.normal(0, 1, turns) + 2.0 * label
            bm25 = np.abs(rng.normal(0, 1, turns)) + 2.5 * label
            hashing = 0.5 * bm25 + rng.normal(0, 0.5, turns)
            position = np.arange(turns) / (turns - 1)
            age = (1 - position) * 100
            starts.append(len(rows) * turns)
            counts.append(turns)
            names.append(f"conversation-{conversation}")
            # The last question of every conversation is a trick question; the others go through the four kinds.
            categories.append(5 if question == questions - 1 else question % 4 + 1)
            rows.append(np.column_stack([label, model, hashing, bm25, 0.5 ** (age / 30), age, position]))
    return Features(
        columns=COLUMNS,
        values=np.vstack(rows),
        starts=np.array(starts),
        counts=np.array(counts),
        conversations=np.array(names),
        categories=np.array(categories),
        revision="made-up",
    )


@pytest.fixture
def features() -> Features:
    return make_features()
