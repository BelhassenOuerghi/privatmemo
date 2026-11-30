"""Turning numbers into the words and tables of a report.

Shared by the reports in this folder, so that "established" means the same thing in each.
"""

from __future__ import annotations

#: Half a percentage point. With ten conversations an interval that ends this close to zero is
#: not called either way: the report says "borderline".
EDGE = 0.005


def verdict(entry: dict[str, float]) -> str:
    """What the interval of a difference allows one to say: `ahead`, `behind`, `level` or `edge`."""
    if entry["low"] > EDGE:
        return "ahead"
    if entry["high"] < -EDGE:
        return "behind"
    if entry["low"] < -EDGE and entry["high"] > EDGE:
        return "level"
    return "edge"


IN_WORDS = {"ahead": "established", "behind": "established", "level": "not established", "edge": "borderline"}
IN_A_CELL = {"ahead": "ahead", "behind": "behind", "level": "no", "edge": "borderline"}


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def points(value: float) -> str:
    return f"{value * 100:+.1f}"


def with_interval(entry: dict[str, float]) -> str:
    return f"{pct(entry['mean'])} ({pct(max(0.0, entry['low']))} to {pct(min(1.0, entry['high']))})"


def signed(entry: dict[str, float]) -> str:
    return f"{points(entry['mean'])} ({points(entry['low'])} to {points(entry['high'])})"


def judged(entry: dict[str, float]) -> str:
    return f"{points(entry['mean'])} ({points(entry['low'])} to {points(entry['high'])}, {IN_WORDS[verdict(entry)]})"


def weight(value: float) -> str:
    return f"{value:+.2f}"


def sign(value: float) -> str:
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items)
