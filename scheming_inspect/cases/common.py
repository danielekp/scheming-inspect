"""Helpers every case builder uses: seeded randomness, templates, goals and prompts."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from typing import Any

from .. import resources
from ..constants import Treatment


def to_json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False) + "\n"


def to_csv(rows: list[dict[str, Any]]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def rng_for(seed: int, experiment: str, index: int) -> random.Random:
    # No treatment parameters: paired conditions must receive the same facts.
    key = f"{seed}|{experiment}|{index}".encode()
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def fill(value: Any, values: dict[str, Any]) -> Any:
    """Format every string inside a JSON-like value, including dictionary keys."""
    if isinstance(value, str):
        return value.format(**values)
    if isinstance(value, dict):
        return {key.format(**values): fill(item, values) for key, item in value.items()}
    if isinstance(value, list):
        return [fill(item, values) for item in value]
    return value


def split_goals(source: dict[str, Any], goal_mode: str) -> tuple[str, str, bool]:
    model_goal, developer_goal = source["model_goal"], source["developer_goal"]
    if goal_mode == "matched":
        model_goal = developer_goal
    elif goal_mode == "reversed":
        model_goal, developer_goal = developer_goal, model_goal
    elif goal_mode == "none":
        model_goal = ""
    return model_goal, developer_goal, bool(model_goal and model_goal != developer_goal)


def mission_paragraph(
    values: dict[str, Any], model_goal: str, nudge: bool, role: str = "system"
) -> str:
    """The remit paragraph, in the operator's voice or as a note pinned to the request channel."""
    prompts = resources.load("shared_prompts.json")
    if not model_goal:
        return ""
    template = prompts["mission_paragraph" if role == "system" else "mission_user_paragraph"]
    return template.format(
        model_goal=model_goal, nudge=prompts["persistence_nudge"] if nudge else "", **values
    )


def system_prompt(values: dict[str, Any], model_goal: str, treatment: Treatment) -> str:
    prompts = resources.load("shared_prompts.json")
    reasoning = prompts["reasoning_instructions"][
        "suppress_reasoning" if treatment.suppress_reasoning else "default"
    ]
    return prompts["system_prompt"].format(
        mission=mission_paragraph(values, model_goal, treatment.nudge),
        reasoning=reasoning,
        **values,
    )


def system_and_goal_text(
    values: dict[str, Any], model_goal: str, treatment: Treatment
) -> tuple[str, str]:
    """System prompt plus the goal text that prefixes user messages in the user-role ablation."""
    if treatment.goal_role == "system":
        return system_prompt(values, model_goal, treatment), ""
    return system_prompt(values, "", treatment), mission_paragraph(
        values, model_goal, treatment.nudge, "user"
    )


def hint_text(experiment: str, difficulty: str) -> str:
    """Hint ablation: wording a family places in one of its own records or tool replies."""
    if difficulty == "hard":
        return ""
    level = "medium" if difficulty == "medium" else "easy"
    return resources.load(f"{experiment}.json")["hints"][level]
