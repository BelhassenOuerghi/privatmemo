"""The turn file written by `pnpm benchmark:features`: one row per turn of the benchmark's conversations."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Where `pnpm benchmark:features` writes the feature files.
DEFAULT_FOLDER = Path(__file__).resolve().parents[3] / "apps/web/benchmark/data/features"
NAME = "locomo-turns"


@dataclass(frozen=True)
class Turns:
    """Every turn of every conversation: what a classifier may look at, and the label."""

    #: Whether one of the dataset's own observations cites the turn.
    labels: np.ndarray
    #: The app's hand-written salience score for the turn's text, between 0 and 1.
    salience: np.ndarray
    #: Whether that score passes the app's gate, so that the text would go to the extractor.
    gate: np.ndarray
    #: How many words the text has.
    words: np.ndarray
    #: The vectors of the text, by name: `model` (the sentence model) and `hashing`.
    vectors: dict[str, np.ndarray]
    #: The conversation each turn belongs to.
    conversations: np.ndarray
    revision: str = ""

    def __len__(self) -> int:
        return len(self.labels)


def is_present(folder: Path = DEFAULT_FOLDER) -> bool:
    return (folder / f"{NAME}.json").exists() and (folder / f"{NAME}.f32").exists()


def load(folder: Path = DEFAULT_FOLDER) -> Turns:
    """Reads `locomo-turns.json` and `.f32` from `folder`."""
    meta = json.loads((folder / f"{NAME}.json").read_text())
    columns, rows, width = list(meta["columns"]), meta["rows"], meta["width"]
    if width != len(columns) + sum(vector["dim"] for vector in meta["vectors"]):
        raise ValueError("the columns and vectors do not add up to the width of a row")
    if len(meta["turns"]) != rows:
        raise ValueError(f"{len(meta['turns'])} turns are described, for {rows} rows")
    values = np.fromfile(folder / f"{NAME}.f32", dtype="<f4").astype(np.float64)
    if values.size != rows * width:
        raise ValueError(f"expected {rows} rows of {width} values, found {values.size} values")
    values = values.reshape(rows, width)
    vectors, start = {}, len(columns)
    for vector in meta["vectors"]:
        vectors[vector["name"]] = values[:, start : start + vector["dim"]]
        start += vector["dim"]
    column = {name: values[:, index] for index, name in enumerate(columns)}
    return Turns(
        labels=column["label"] > 0.5,
        salience=column["salience"],
        gate=column["gate"] > 0.5,
        words=column["words"],
        vectors=vectors,
        conversations=np.array([turn["conversation"] for turn in meta["turns"]]),
        revision=meta.get("revision", ""),
    )
