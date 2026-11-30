"""`python -m ranker`: run the evaluation and write the results, or check them.

Without arguments, writes `results.json`, `weights.json` and `RESULTS.md` to `research/ranker`.
With `--check`, recomputes everything and compares it with what is committed there:

- every number must agree with `results.json` to within a tenth of a percentage point.
  Byte-for-byte equality is not asked for, because the arithmetic underneath may differ
  slightly between machines;
- the report rendered from the recomputed numbers must read the same as the one rendered
  from the committed numbers once the numbers are taken out: the same verdicts, the same
  conclusions, the same order of rows;
- `RESULTS.md` and `weights.json` must be exactly what the committed `results.json` gives, so
  neither can be edited by hand.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from common.checking import differences, largest_difference, reads_differently

from .data import DEFAULT_FOLDER, TEXT_ONLY, WITH_SPEAKER, is_present, load
from .report import compute, render, weights_file

OUTPUT = Path(__file__).resolve().parents[2] / "ranker"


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
    except (KeyError, TypeError, IndexError, ValueError) as error:
        return [*found, f"results.json cannot be rendered: {error!r}"]
    found += [
        f"{name} is not what results.json gives. It is generated: run `pnpm research:ranker`."
        for name, text in expected.items()
        if name != "results.json" and (folder / name).read_text() != text
    ]
    # Numbers that agree within the tolerance can still fall on two sides of a line the report
    # draws: a verdict, a conclusion, the order of two rows. Then the words differ.
    if not differences(committed, fresh):
        found += reads_differently(expected["RESULTS.md"], render(fresh))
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
