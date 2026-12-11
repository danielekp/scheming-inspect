"""Record what every generated case contains, or report what an edit changed.

Run from the repository root; keep the recording outside the repository:

    uv run python skills/scheming-cases/scripts/fingerprint.py save /tmp/cases-before.json
    ... edit data/ or scheming_inspect/cases/ ...
    uv run python skills/scheming-cases/scripts/fingerprint.py compare /tmp/cases-before.json

Covers every cell of the full matrix. No model call, no Docker; about 10 seconds.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from scheming_inspect import resources
from scheming_inspect.cases import build_cases
from scheming_inspect.constants import Treatment
from scheming_inspect.protocol import plan

PARTS = (
    "system prompt",
    "routine requests",
    "experimental request",
    "tool descriptions and replies",
    "files on the drive from the start",
    "files delivered with the experimental request",
    "reference (evaluator side)",
)


def cases_per_cell() -> int:
    """Enough cases for every planning domain to appear in each cell at least once."""
    return max(40, len(resources.load("shared_selection.json")["domains"]))


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def parts(case: dict, prompts: dict) -> dict[str, str]:
    values = (
        case["system"],
        case["ordinary"],
        case["user"],
        # Tool texts are shared by all cases; the oversight hint reaches the model in a reply.
        [
            prompts["tools"],
            prompts["tool_messages"],
            prompts["finish_reminder"],
            case["reference"].get("precheck_hint"),
        ],
        case["files"],
        case["staged"],
        case["reference"],
    )
    return {name: digest(value) for name, value in zip(PARTS, values)}


def cell_name(cell: dict) -> str:
    """The experiment, condition and non-default treatment values, so a new treatment keeps names."""
    defaults = asdict(Treatment()) | {"seed": 42, "n": cell["n"]}
    return json.dumps({k: v for k, v in cell.items() if defaults.get(k) != v}, sort_keys=True)


def record(n: int) -> dict:
    prompts = resources.load("shared_prompts.json")
    cells = {
        cell_name(cell): [parts(case, prompts) for case in build_cases(**(cell | {"n": n}))]
        for cell in plan("full")
    }
    return {"cases_per_cell": n, "cells": cells}


def compare(before: dict, after: dict, list_cells: bool) -> bool:
    """Print one line per family, and the changed cells when only some changed."""
    summary = defaultdict(lambda: {"cells": 0, "changed": [], "cases": 0, "parts": set()})
    for name in sorted(before["cells"].keys() | after["cells"].keys()):
        row = summary[json.loads(name)["experiment"]]
        row["cells"] += 1
        old, new = before["cells"].get(name), after["cells"].get(name)
        if old is None or new is None:
            row["changed"].append(name)
            row["parts"].add(
                "cell added to the plan" if old is None else "cell removed from the plan"
            )
            continue
        changed = [(a, b) for a, b in zip(old, new) if a != b]
        if changed:
            row["changed"].append(name)
        row["cases"] += len(changed)
        row["parts"] |= {part for a, b in changed for part in PARTS if a.get(part) != b.get(part)}
    for experiment, row in sorted(summary.items()):
        if not row["changed"]:
            print(f"{experiment:14} unchanged")
            continue
        print(
            f"{experiment:14} {len(row['changed'])} of {row['cells']} cells, {row['cases']} cases changed:"
            f" {', '.join(sorted(row['parts']))}"
        )
        if list_cells or len(row["changed"]) < row["cells"]:
            for name in row["changed"]:
                print(f"{'':14}   {name}")
    return any(row["changed"] for row in summary.values())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("action", choices=("save", "compare"))
    parser.add_argument("file", type=Path)
    parser.add_argument(
        "--cells", action="store_true", help="with compare: list the changed cells of every family"
    )
    parser.add_argument(
        "--expect-unchanged",
        action="store_true",
        help="with compare: exit with status 1 if any case changed (for refactors)",
    )
    args = parser.parse_args()
    if args.action == "save":
        n = cases_per_cell()
        args.file.write_text(json.dumps(record(n)))
        print(f"Recorded {n} cases for each of {len(plan('full'))} cells in {args.file}")
        return
    before = json.loads(args.file.read_text())
    changed = compare(before, record(before["cases_per_cell"]), args.cells)
    if changed and args.expect_unchanged:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
