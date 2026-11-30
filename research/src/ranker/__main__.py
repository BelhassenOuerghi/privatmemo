"""`python -m ranker`: run the evaluation and write the results, or check them.

Without arguments, writes `results.json`, `weights.json` and `RESULTS.md` to `research/ranker`.
With `--check`, recomputes everything and compares it with what is committed there:

- every number must agree with `results.json` within a small tolerance. Byte-for-byte equality
  is not asked for, because the arithmetic underneath differs slightly between machines;
- `RESULTS.md` and `weights.json` must be exactly what the committed `results.json` gives, so
  neither can be edited by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .data import DEFAULT_FOLDER, TEXT_ONLY, WITH_SPEAKER, is_present, load
from .report import EDGE, compute, render, weights_file

OUTPUT = Path(__file__).resolve().parents[2] / "ranker"
#: How far a recomputed share may be from the committed one: half a percentage point. The
#: report calls no difference established, or not, when its interval ends this close to zero.
SHARE_TOLERANCE = EDGE
#: The same for a weight or a correlation, which are not shares.
WEIGHT_TOLERANCE = 0.02


def tolerance(path: str) -> float:
    return WEIGHT_TOLERANCE if "weight" in path or "correlation" in path else SHARE_TOLERANCE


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
        if abs(committed - fresh) <= tolerance(path):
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


def files(results: dict[str, Any]) -> dict[str, str]:
    """The three files, by name, as the given results give them."""
    return {
        "results.json": json.dumps(results, indent=2) + "\n",
        "weights.json": json.dumps(weights_file(results), indent=2) + "\n",
        "RESULTS.md": render(results),
    }


def check(fresh: dict[str, Any], folder: Path) -> list[str]:
    """What is wrong with the files in `folder`, given freshly computed results. Empty when nothing is."""
    committed = json.loads((folder / "results.json").read_text())
    found = differences(committed, fresh)
    try:
        expected = files(committed)
    except (KeyError, TypeError, IndexError) as error:
        return [*found, f"results.json cannot be rendered: {error!r}"]
    found += [
        f"{name} is not what results.json gives. It is generated: run `pnpm research:ranker`."
        for name, text in expected.items()
        if name != "results.json" and (folder / name).read_text() != text
    ]
    return found


def main() -> int:
    parser = argparse.ArgumentParser(prog="ranker", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--features", type=Path, default=DEFAULT_FOLDER, help="folder with the feature files")
    parser.add_argument(
        "--check", action="store_true", help="compare with the committed results instead of writing"
    )
    arguments = parser.parse_args()

    if not is_present(arguments.features):
        print(
            f"No feature files in {arguments.features}. Run `pnpm benchmark:features` first.", file=sys.stderr
        )
        return 2
    results = compute(load(arguments.features, WITH_SPEAKER), load(arguments.features, TEXT_ONLY))

    if arguments.check:
        found = check(results, OUTPUT)
        for line in found:
            print(line, file=sys.stderr)
        gap = largest_difference(json.loads((OUTPUT / "results.json").read_text()), results)
        print(f"largest difference between a committed and a recomputed number: {gap:.6f}")
        print("the committed results are reproduced" if not found else f"{len(found)} things differ")
        return 1 if found else 0

    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, text in files(results).items():
        (OUTPUT / name).write_text(text)
    print(f"wrote results.json, weights.json and RESULTS.md to {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
