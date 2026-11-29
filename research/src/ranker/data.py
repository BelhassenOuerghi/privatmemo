"""The feature file written by `pnpm benchmark:features`: one row per question and turn."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Where `pnpm benchmark:features` writes the feature file.
DEFAULT_FOLDER = Path(__file__).resolve().parents[3] / "apps/web/benchmark/data/features"


@dataclass(frozen=True)
class Features:
    """Scores of every turn for every question, with the label.

    The rows of one question are contiguous: question ``i`` owns rows
    ``starts[i] : starts[i] + counts[i]``, one per turn of its conversation, in order.
    """

    columns: tuple[str, ...]
    values: np.ndarray
    starts: np.ndarray
    counts: np.ndarray
    conversations: np.ndarray
    categories: np.ndarray
    revision: str = ""

    def column(self, name: str) -> np.ndarray:
        return self.values[:, self.columns.index(name)]

    @property
    def labels(self) -> np.ndarray:
        return self.column("label") > 0.5

    def rows_of(self, questions: np.ndarray) -> np.ndarray:
        """A mask over rows that selects the rows of the given questions (a mask over questions)."""
        return np.repeat(questions, self.counts)

    def __len__(self) -> int:
        return len(self.starts)


def load(folder: Path) -> Features:
    """Reads `locomo.json` and `locomo.f32` from `folder`."""
    meta = json.loads((folder / "locomo.json").read_text())
    columns = tuple(meta["columns"])
    values = np.fromfile(folder / "locomo.f32", dtype="<f4").astype(np.float64)
    if values.size != meta["rows"] * len(columns):
        raise ValueError(f"expected {meta['rows']} rows of {len(columns)} values, found {values.size} values")
    questions = meta["questions"]
    return Features(
        columns=columns,
        values=values.reshape(meta["rows"], len(columns)),
        starts=np.array([q["start"] for q in questions], dtype=np.int64),
        counts=np.array([q["count"] for q in questions], dtype=np.int64),
        conversations=np.array([q["conversation"] for q in questions]),
        categories=np.array([q["category"] for q in questions], dtype=np.int64),
        revision=meta.get("revision", ""),
    )
