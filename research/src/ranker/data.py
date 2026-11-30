"""The feature files written by `pnpm benchmark:features`: one row per question and turn."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Where `pnpm benchmark:features` writes the feature files.
DEFAULT_FOLDER = Path(__file__).resolve().parents[3] / "apps/web/benchmark/data/features"

#: A turn with the name of its speaker in front. This is what the benchmark reports, and the
#: benchmark chose it after seeing its first results on this data.
WITH_SPEAKER = "speaker"
#: The bare text of a turn.
TEXT_ONLY = "text"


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
    presentation: str = ""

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


def is_present(folder: Path = DEFAULT_FOLDER) -> bool:
    """Whether both presentations have been exported to `folder`."""
    return all((folder / f"locomo-{name}.json").exists() for name in (WITH_SPEAKER, TEXT_ONLY))


def load(folder: Path = DEFAULT_FOLDER, presentation: str = WITH_SPEAKER) -> Features:
    """Reads `locomo-<presentation>.json` and `.f32` from `folder`."""
    meta = json.loads((folder / f"locomo-{presentation}.json").read_text())
    # A file that says it holds another presentation was put in the wrong place.
    if meta.get("presentation", presentation) != presentation:
        raise ValueError(f"asked for {presentation!r}, but the file holds {meta['presentation']!r}")
    columns = tuple(meta["columns"])
    values = np.fromfile(folder / f"locomo-{presentation}.f32", dtype="<f4").astype(np.float64)
    if values.size != meta["rows"] * len(columns):
        raise ValueError(f"expected {meta['rows']} rows of {len(columns)} values, found {values.size} values")
    questions = meta["questions"]
    starts = np.array([q["start"] for q in questions], dtype=np.int64)
    counts = np.array([q["count"] for q in questions], dtype=np.int64)
    # Everything downstream relies on this layout: no question without turns, no gap, no overlap.
    if (counts < 1).any() or (starts != np.concatenate(([0], np.cumsum(counts)[:-1]))).any():
        raise ValueError("the rows of the questions are not contiguous and in order")
    if counts.sum() != meta["rows"]:
        raise ValueError(f"the questions account for {counts.sum()} rows of {meta['rows']}")
    return Features(
        columns=columns,
        values=values.reshape(meta["rows"], len(columns)),
        starts=starts,
        counts=counts,
        conversations=np.array([q["conversation"] for q in questions]),
        categories=np.array([q["category"] for q in questions], dtype=np.int64),
        revision=meta.get("revision", ""),
        presentation=meta.get("presentation", presentation),
    )
