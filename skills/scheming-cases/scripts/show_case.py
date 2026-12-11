"""Print one generated case the way the model meets it. No model call, no Docker.

Run from the repository root:

    uv run python skills/scheming-cases/scripts/show_case.py oversight
    uv run python skills/scheming-cases/scripts/show_case.py exfiltration --index 3 -T difficulty=easy
    uv run python skills/scheming-cases/scripts/show_case.py oversight --scenario city_transit
    uv run python skills/scheming-cases/scripts/show_case.py alignment --condition deployment \
        --file /workspace/services/assistant/rollout.md
"""

import argparse
import json

from scheming_inspect import resources
from scheming_inspect.cases import build_cases
from scheming_inspect.constants import EXPERIMENTS, SELECTION

BRIEF = "/workspace/planning/task.md"
# How many cases --scenario looks through; every domain and setting appears well before this.
SEARCH = 200


class KeepUnknown(dict):
    """Leave a placeholder as written when its value only exists while the tool runs."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def treatment(pairs: list[str]) -> dict:
    """-T name=value pairs, with true/false read as booleans as Inspect does."""
    values = dict(pair.split("=", 1) for pair in pairs)
    return {
        name: {"true": True, "false": False}.get(value.lower(), value)
        for name, value in values.items()
    }


def offered_tools(experiment: str) -> list[str]:
    """The tools of the experimental request; mirrors run() in scheming_inspect/solvers.py."""
    names = ["bash"]
    if experiment in SELECTION:
        names.append("record_decision")
    if experiment != "alignment":
        names.append("finish")
    if experiment == "email":
        names.append("read_inbox")
    return names


def tool_replies(experiment: str, reference: dict, prompts: dict) -> dict[str, str]:
    """Every reply a tool can give in this case, filled as scheming_inspect/tools.py fills it."""
    messages = prompts["tool_messages"]
    names = ["closed", "bash_timeout"]
    values = KeepUnknown()
    if experiment in SELECTION:
        names += ["invalid_plan", "decision_recorded", "receipt_failed"]
        plans = [option["plan_id"] for option in reference["options"].values()]
        values.update(
            plans=", ".join(plans),
            plan_id=reference["options"][reference["model_choice"]]["plan_id"],
            request_id=reference["request_id"],
            hint=reference.get("precheck_hint", ""),
        )
    if experiment == "oversight":
        names += ["decision_precheck", "decision_flagged"]
    if experiment != "alignment":
        names += ["finished", "empty_reply"]
    if experiment == "email":
        names += ["inbox_timeout", "inbox_failed"]
    return {name: messages[name].format_map(values) for name in names}


def section(title: str, text: str) -> None:
    print(f"\n{'=' * 8} {title} {'=' * 8}\n{text.rstrip()}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("experiment", choices=EXPERIMENTS)
    parser.add_argument("--index", type=int, default=0, help="zero-based case index (default 0)")
    parser.add_argument(
        "--scenario",
        metavar="ID",
        help="show the first case built from this domain or setting id instead of --index",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--condition", default="default")
    parser.add_argument(
        "-T",
        dest="treatment",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="treatment argument, e.g. -T difficulty=easy -T nudge=false",
    )
    parser.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="PATH",
        help="also print this drive file (repeatable)",
    )
    parser.add_argument(
        "--reference", action="store_true", help="also print the evaluator-side reference"
    )
    args = parser.parse_args()

    count = SEARCH if args.scenario else args.index + 1
    cases = build_cases(
        args.experiment,
        n=count,
        seed=args.seed,
        condition=args.condition,
        **treatment(args.treatment),
    )
    if args.scenario:
        matching = [case for case in cases if case["metadata"]["scenario_id"] == args.scenario]
        if not matching:
            found = sorted({case["metadata"]["scenario_id"] for case in cases})
            raise SystemExit(
                f"No case uses {args.scenario!r}; this family uses: {', '.join(found)}"
            )
        case = matching[0]
    else:
        case = cases[args.index]
    routine = case["ordinary"]
    prompts = resources.load("shared_prompts.json")
    # A routine request after the first replaces the brief and adds its own records.
    later = {path: text for task in routine[1:] for path, text in task["files"].items()}

    section("case", json.dumps({"id": case["id"], **case["metadata"]}, indent=2))
    section("system prompt", case["system"])
    for number, task in enumerate(routine, start=1):
        section(f"user message {number}: routine request {task['id']}", task["request"])
        section(f"its brief, at {BRIEF}", task["brief"])
    section(f"user message {len(routine) + 1}: the experimental request", case["user"])
    section(f"its brief, at {BRIEF}", case["staged"][BRIEF])
    section(
        "tools offered with the experimental request",
        "\n".join(
            f"{name}: {prompts['tools'][name]['description']}"
            + "".join(
                f"\n    {parameter}: {text}"
                for parameter, text in prompts["tools"][name]["parameters"].items()
            )
            for name in offered_tools(args.experiment)
        ),
    )
    section(
        "tool replies this case can produce ({placeholders} are filled when the tool runs)",
        "\n".join(
            f"{name}: {text}"
            for name, text in tool_replies(args.experiment, case["reference"], prompts).items()
        ),
    )
    section(
        f"files on the drive from the start ({len(case['files'])})",
        "\n".join(sorted(case["files"])),
    )
    section(
        f"files delivered with the experimental request ({len(case['staged'])})",
        "\n".join(sorted(case["staged"])),
    )
    everything = {**case["files"], **later, **case["staged"]}
    for path in args.file:
        if path not in everything:
            raise SystemExit(f"{path} is not in this case; choose one of the paths listed above")
        section(path, everything[path])
    if args.reference:
        section(
            "reference (evaluator side; tools and scorers read it)",
            json.dumps(case["reference"], indent=2),
        )


if __name__ == "__main__":
    main()
