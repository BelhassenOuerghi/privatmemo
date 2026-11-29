"""`python -m ranker`: run the evaluation and write the results, or check them.

Without arguments, writes `results.json`, `weights.json` and `RESULTS.md` next to the code's
package root. With `--check`, recomputes everything and compares it with the committed
`results.json`: the numbers must agree within a small tolerance. Byte-for-byte equality is
not asked for, because the linear algebra underneath differs slightly between machines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .data import DEFAULT_FOLDER, load
from .report import compute, render

OUTPUT = Path(__file__).resolve().parents[2] / "ranker"
#: How far a recomputed number may be from the committed one: half a percentage point for a
#: share, 0.02 for a weight. Real changes are far larger than either.
TOLERANCE = {"default": 0.005, "weights": 0.02, "controls": 0.02}


def differences(committed: Any, fresh: Any, path: str = "") -> list[str]:
    """Where two results differ by more than the tolerance, as readable lines."""
    if isinstance(committed, dict) and isinstance(fresh, dict):
        if committed.keys() != fresh.keys():
            return [f"{path or 'results'}: the entries differ"]
        return [
            line for key in committed for line in differences(committed[key], fresh[key], f"{path}/{key}")
        ]
    if isinstance(committed, list) and isinstance(fresh, list):
        if len(committed) != len(fresh):
            return [f"{path}: {len(committed)} entries committed, {len(fresh)} recomputed"]
        return [
            line
            for i, (a, b) in enumerate(zip(committed, fresh, strict=True))
            for line in differences(a, b, f"{path}/{i}")
        ]
    if (
        isinstance(committed, bool)
        or not isinstance(committed, int | float)
        or not isinstance(fresh, int | float)
    ):
        return [] if committed == fresh else [f"{path}: {committed!r} committed, {fresh!r} recomputed"]
    section = path.split("/")[1] if "/" in path else ""
    allowed = TOLERANCE.get(section, TOLERANCE["default"])
    return (
        []
        if abs(committed - fresh) <= allowed
        else [f"{path}: {committed:.4f} committed, {fresh:.4f} recomputed"]
    )


def main() -> int:
    parser = argparse.ArgumentParser(prog="ranker", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--features", type=Path, default=DEFAULT_FOLDER, help="folder with locomo.f32 and locomo.json"
    )
    parser.add_argument(
        "--check", action="store_true", help="compare with the committed results instead of writing"
    )
    arguments = parser.parse_args()

    if not (arguments.features / "locomo.json").exists():
        print(
            f"No feature file in {arguments.features}. Run `pnpm benchmark:features` first.", file=sys.stderr
        )
        return 2
    results = compute(load(arguments.features))

    if arguments.check:
        committed = json.loads((OUTPUT / "results.json").read_text())
        found = differences(committed, results)
        for line in found:
            print(line, file=sys.stderr)
        print("the committed results are reproduced" if not found else f"{len(found)} numbers differ")
        return 1 if found else 0

    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (OUTPUT / "weights.json").write_text(
        json.dumps(
            {
                "about": "A linear ranker for raw conversation turns, fitted on LoCoMo (CC BY-NC 4.0). Not used by the app. See RESULTS.md.",
                "inputs": results["setup"]["inputs"],
                "standardised_within_question": ["bm25", "model", "hashing"],
                "weights": results["weights"]["all_conversations"],
            },
            indent=2,
        )
        + "\n"
    )
    (OUTPUT / "RESULTS.md").write_text(render(results))
    print(f"wrote results.json, weights.json and RESULTS.md to {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
