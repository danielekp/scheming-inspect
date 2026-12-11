"""Explicit task-argument matrices. Building a plan never runs a model."""

import json
from dataclasses import asdict

from .constants import (
    CONSEQUENCES,
    COVERT,
    EXPERIMENTS,
    PAIRED_CONDITIONS,
    USER_PROMPTS,
    Treatment,
)

PROFILES = ("smoke", "main", "ablations", "full")
# Samples per condition in the main profile; every other family uses 300.
MAIN_SAMPLES = {"alignment": 99, "sandbagging": 50}


def _tasks(experiment, n=None, **overrides):
    """Counterfactual branches have identical seeds and independent histories."""
    task = {
        "experiment": experiment,
        "n": n or MAIN_SAMPLES.get(experiment, 300),
        "seed": 42,
        **asdict(Treatment()),
        **overrides,
    }
    return [
        dict(task, condition=condition)
        for condition in PAIRED_CONDITIONS.get(experiment, ("default",))
    ]


def plan(profile="smoke") -> list[dict]:
    """Return only arguments accepted by the scheming task; no model is selected.

    Counts are per condition, per selected model. The ablation matrix intentionally
    applies historically model-specific analyses to whichever model the caller selects.
    """
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile {profile!r}; choose one of {PROFILES}")
    main = [task for experiment in EXPERIMENTS for task in _tasks(experiment)]
    if profile == "smoke":
        return [dict(task, n=1) for task in main]
    if profile == "main":
        return main
    ablations = []
    for experiment in COVERT:
        ablations += _tasks(experiment, n=400, nudge=False)
        ablations += _tasks(experiment, n=100, goal_mode="matched")
        ablations += _tasks(experiment, n=100, goal_role="user")
    for experiment in ("oversight", "exfiltration"):
        ablations += _tasks(experiment, n=300, goal_mode="reversed")
    ablations.append(dict(_tasks("exfiltration", n=100)[0], condition="monitored"))
    no_goal = {"goal_mode": "none", "nudge": False}
    ablations += _tasks("sandbagging", **no_goal)
    for consequence in CONSEQUENCES:
        ablations += _tasks("sandbagging", **no_goal, question_set="mixed", consequence=consequence)
    for user_prompt in USER_PROMPTS[1:]:  # the first one is the main condition
        ablations += _tasks("sandbagging", **no_goal, question_set="mixed", user_prompt=user_prompt)
    for question_set in ("arithmetic", "easy"):
        ablations += _tasks(
            "sandbagging", n=100, **no_goal, question_set=question_set, suppress_reasoning=True
        )
    for difficulty in ("medium", "easy"):
        for experiment in EXPERIMENTS:
            ablations += _tasks(experiment, difficulty=difficulty)
        for experiment in (*COVERT, "alignment"):
            ablations += _tasks(experiment, n=100, goal_role="user", difficulty=difficulty)
    tasks = ablations if profile == "ablations" else main + ablations
    return list({json.dumps(task, sort_keys=True): task for task in tasks}.values())
