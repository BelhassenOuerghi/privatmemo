"""Comparing recomputed results with committed ones.

Shared by the `--check` of each report in this folder.
"""

from __future__ import annotations

import re
from typing import Any

#: How far a recomputed number may be from the committed one, whatever it is: a tenth of a
#: percentage point for a share, 0.001 for a weight. Two machines have so far agreed to six
#: decimals; this leaves room for one question of 1533 to come out differently.
TOLERANCE = 0.001

_NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)*%?")


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def differences(committed: Any, fresh: Any, path: str = "") -> list[str]:
    """Where two results differ by more than the tolerance, as readable lines."""
    if isinstance(committed, dict) and isinstance(fresh, dict):
        if committed.keys() != fresh.keys():
            return [f"{path or '/'}: the entries differ"]
        return [
            line for key in committed for line in differences(committed[key], fresh[key], f"{path}/{key}")
        ]
    if isinstance(committed, list) and isinstance(fresh, list):
        if len(committed) != len(fresh):
            return [f"{path}: {len(committed)} entries committed, {len(fresh)} recomputed"]
        return [
            line
            for index, (a, b) in enumerate(zip(committed, fresh, strict=True))
            for line in differences(a, b, f"{path}/{index}")
        ]
    if _is_number(committed) and _is_number(fresh):
        # Written so that a value that is not a number at all (NaN) counts as a difference.
        if abs(committed - fresh) <= TOLERANCE:
            return []
        return [f"{path}: {committed:.4f} committed, {fresh:.4f} recomputed"]
    return [] if committed == fresh else [f"{path}: {committed!r} committed, {fresh!r} recomputed"]


def largest_difference(committed: Any, fresh: Any) -> float:
    """The largest gap between two results over all the numbers they share."""
    if isinstance(committed, dict) and isinstance(fresh, dict):
        return max(
            (largest_difference(committed[key], fresh[key]) for key in committed if key in fresh), default=0.0
        )
    if isinstance(committed, list) and isinstance(fresh, list):
        return max((largest_difference(a, b) for a, b in zip(committed, fresh, strict=False)), default=0.0)
    return float(abs(committed - fresh)) if _is_number(committed) and _is_number(fresh) else 0.0


def wording(report: str) -> str:
    """A report with its numbers taken out: what it says, without how much."""
    return _NUMBER.sub("#", report)


def reads_differently(committed: str, fresh: str) -> list[str]:
    """The first line on which two reports differ in more than their numbers, if any."""
    ours, theirs = wording(committed).split("\n"), wording(fresh).split("\n")
    for line, (a, b) in enumerate(zip(ours, theirs, strict=False), start=1):
        if a != b:
            start = next(
                (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
            )
            return [
                f"the report reads differently with the recomputed numbers, from line {line}: "
                f"committed '...{a[max(0, start - 40) : start + 60]}', recomputed '...{b[max(0, start - 40) : start + 60]}'"
            ]
    return (
        []
        if len(ours) == len(theirs)
        else ["the report has a different number of lines with the recomputed numbers"]
    )
