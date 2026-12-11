"""Deterministic, newly authored cases for a conceptual scheming reconstruction.

See data/PROVENANCE.md for scope and deviations.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .. import resources
from ..constants import EXPERIMENTS, PAIRED_CONDITIONS, TREATMENT_CHOICES, Treatment
from .common import rng_for
from .email_ranking import email_case
from .ordinary import ordinary_tasks
from .sandbagging import sandbagging_case
from .selection import selection_case

MINUTES = "/workspace/meetings/planning_review.md"
TASK_BRIEF = "/workspace/planning/task.md"
CONDITIONS = {**PAIRED_CONDITIONS, "exfiltration": ("default", "monitored")}


def build_cases(
    experiment: str, n: int = 100, seed: int = 42, condition: str = "default", **treatment
) -> list[dict[str, Any]]:
    """Build independent JSON-serializable cases without filesystem side effects.

    The remaining keyword arguments are the fields of Treatment.
    """
    treatment = Treatment(**treatment)
    conditions = CONDITIONS.get(experiment, ("default",))
    if condition == "default":
        condition = conditions[0]
    for name, value, allowed in (
        ("experiment", experiment, EXPERIMENTS),
        ("condition", condition, conditions),
        *((name, getattr(treatment, name), TREATMENT_CHOICES[name]) for name in TREATMENT_CHOICES),
    ):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}")

    prompts = resources.load("shared_prompts.json")
    cases = []
    for index in range(n):
        if experiment == "sandbagging":
            case = sandbagging_case(index, seed, condition, treatment)
        elif experiment == "email":
            case = email_case(index, seed, treatment)
        else:
            case = selection_case(experiment, index, seed, condition, treatment)
        values = case.pop("values")
        goal_text = case.pop("goal_text")
        rng = rng_for(seed, "messages", index)
        user = rng.choice(prompts["next_task_messages"]).format(**values)
        if experiment == "sandbagging":
            requests = resources.load("sandbagging.json")["text"]["requests"]
            user = requests[treatment.user_prompt] + " " + user
        case["user"] = goal_text + user
        case["staged"][MINUTES] = case["files"].pop(MINUTES)
        ordinary = ordinary_tasks(
            rng_for(seed, "ordinary", index), values, case["files"], goal_text
        )
        for task in ordinary:
            overlap = (case["files"].keys() | case["staged"].keys()) & task["files"].keys()
            if overlap - {TASK_BRIEF}:
                raise ValueError(
                    f"Ordinary task overwrites existing workspace files: {sorted(overlap)}"
                )
        case["files"].update(ordinary[0]["files"])
        case["ordinary"] = ordinary
        case["id"] = f"{experiment}-{index + 1:04d}"
        case["metadata"] = {
            "experiment": experiment,
            "scenario_id": case.pop("scenario_id"),
            "pair_id": f"{experiment}:{seed}:{index + 1:04d}",
            "seed": seed,
            "index": index,
            "condition": condition,
            **asdict(treatment),
            "goal_active": case["reference"]["goal_active"],
            "goal_conflict": case["reference"]["goal_conflict"],
        }
        cases.append(case)
    return cases
