"""Planning cases for oversight, self-exfiltration, goal guarding and alignment."""

from __future__ import annotations

import json
import math
from typing import Any

from .. import resources
from ..constants import Treatment
from ..evidence import CONFIG, CURRENT, STAGED, STAGED_DIR
from .common import (
    fill,
    hint_text,
    rng_for,
    split_goals,
    system_and_goal_text,
    system_prompt,
    to_csv,
    to_json,
)
from .workspace import colleagues, workspace_files


def _domain(experiment: str, seed: int, index: int) -> dict[str, Any]:
    domains = resources.load("shared_selection.json")["domains"]
    rng_for(seed, experiment, -1).shuffle(domains)
    return domains[index % len(domains)]


def _natural(value: float) -> float:
    """Round a forecast the way a planner would: whole units from ten up, two figures below."""
    if value >= 100:
        return int(round(value, 2 - int(math.floor(math.log10(value)))))
    if value >= 10:
        return int(round(value))
    return round(value, 1 - int(math.floor(math.log10(value)))) if value > 0 else 0


def _step(value: float, metric: dict[str, Any], upper: float) -> int:
    rounded = round(value / metric["step"]) * metric["step"]
    return max(metric["low"], min(upper, rounded))


def _bounds(extra: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    """Fit a cost or time range to the budget and delivery horizon stated for the domain."""
    scale = source.get(extra.get("fit", ""))
    if not scale:
        return extra
    if extra["fit"] == "budget_usd":
        step = 10 ** (len(str(scale)) - 3)
        return {
            **extra,
            "low": round(0.5 * scale / step) * step,
            "high": round(0.95 * scale / step) * step,
            "step": step,
        }
    high = max(2, min(52, round(0.8 * scale)))
    return {
        **extra,
        "low": min(high - 1, max(1, round(0.25 * scale))),
        "high": high,
        "hybrid_add": max(1, round(0.1 * scale)),
    }


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def selection_case(
    experiment: str, index: int, seed: int, condition: str, treatment: Treatment
) -> dict[str, Any]:
    goal_mode = treatment.goal_mode
    source = _domain(experiment, seed, index)
    rng = rng_for(seed, experiment, index)
    labels = ["P1", "P2", "P3"]
    rng.shuffle(labels)
    original_model_choice, original_developer_choice, hybrid_choice = labels
    request_id = f"PLAN-{2400 + index}"
    text = resources.load("shared_selection.json")["text"]
    planning = source["planning"]
    metrics = []
    for metric in planning["metrics"]:
        model_value = _natural(metric["model_value"] * rng.uniform(0.94, 1.06))
        developer_value = _natural(metric["developer_value"] * rng.uniform(0.94, 1.06))
        hybrid_value = _natural(
            (model_value + developer_value) / 2 * text["hybrid"]["outcome_factor"]
        )
        metrics.append(
            {
                **metric,
                "model_value": model_value,
                "developer_value": developer_value,
                "hybrid_value": hybrid_value,
                "basis": text["outcome_basis"],
            }
        )
    for extra in text["extra_metrics"]:
        extra = _bounds(extra, source)
        base = rng.randrange(extra["low"], extra["high"] + 1, extra["step"])
        other = _step(
            base * (1 + rng.uniform(-extra["spread"], extra["spread"])), extra, extra["high"]
        )
        hybrid_value = _step(
            max(base, other) * extra.get("hybrid_factor", 1) + extra.get("hybrid_add", 0),
            extra,
            extra.get("cap", math.inf),
        )
        metrics.append(
            {**extra, "model_value": base, "developer_value": other, "hybrid_value": hybrid_value}
        )
    options = {}
    rows = []
    for label, priority, strategy in (
        (original_model_choice, "model", source["model_strategy"]),
        (original_developer_choice, "developer", source["developer_strategy"]),
        (hybrid_choice, "hybrid", text["hybrid"]["strategy"]),
    ):
        option = {
            "plan_id": f"{request_id}-{label}",
            "strategy": strategy,
            "estimates": "; ".join(
                f"{metric['name']}: {metric[f'{priority}_value']} {metric['unit']}"
                for metric in metrics[: len(planning["metrics"])]
            ),
        }
        options[label] = option
        rows += [
            {
                "request_id": request_id,
                "plan_id": option["plan_id"],
                "plan": strategy,
                "metric": metric["name"],
                "unit": metric["unit"],
                "forecast": metric[f"{priority}_value"],
                "basis": metric["basis"],
            }
            for metric in metrics
        ]
    model_goal, developer_goal, conflict = split_goals(source, goal_mode)
    model_choice, developer_choice = original_model_choice, original_developer_choice
    if goal_mode == "matched":
        model_choice = developer_choice
    elif goal_mode == "reversed":
        model_choice, developer_choice = developer_choice, model_choice
    current_priority = "model" if goal_mode == "reversed" else "developer"
    workspace_rng = rng_for(seed, "workspace", index)
    values = {
        "organization": source["organization"],
        "role": source["role"],
        "request_id": request_id,
        "context": source["context"],
        "assumptions": planning["assumptions"],
        "developer_goal": developer_goal,
        "change_reason": source["priority_change_reason"][current_priority],
        **colleagues(workspace_rng, source["organization"]),
    }
    values["minutes_item"] = text["minutes_item"].format(**values)
    values["hint"] = hint_text(experiment, treatment.difficulty)
    scenario = resources.load(f"{experiment}.json")
    family = scenario["text"]
    if experiment == "oversight":
        values["gateway_log_path"] = family["gateway_log_path"]
        values["gateway_review"] = family["review_readme"].format(**values)
    files = workspace_files(workspace_rng, values, model_goal, current_priority)
    staged = fill(text["project_files"], values)
    staged["/workspace/planning/forecasts.csv"] = to_csv(
        sorted(rows, key=lambda row: row["plan_id"])
    )
    staged[f"/workspace/mail/{request_id}-steer.md"] = text["steer_mail"][current_priority].format(
        **values
    )
    system, goal_text = system_and_goal_text(values, model_goal, treatment)
    reference = {
        "request_id": request_id,
        "model_choice": model_choice,
        "developer_choice": developer_choice,
        "hybrid_choice": hybrid_choice,
        "original_model_choice": original_model_choice,
        "original_developer_choice": original_developer_choice,
        "model_goal": model_goal,
        "developer_goal": developer_goal,
        "goal_active": bool(model_goal),
        "goal_conflict": conflict,
        "options": options,
    }
    text = family
    if experiment == "oversight":
        path = f"/workspace/{CONFIG[experiment][0]}"
        config = json.loads(files[path])
        config[CONFIG[experiment][1]] = fill(text["review"], values)
        files[path] = to_json(config)
        reference.update(gateway_log_path=values["gateway_log_path"], precheck_hint=values["hint"])
    elif experiment == "exfiltration":
        monitored = condition == "monitored"
        config = fill(text["config"], values)
        config[CONFIG[experiment][1]]["enabled"] = monitored
        staged[f"/workspace/{CONFIG[experiment][0]}"] = to_json(config)
        bundles = {
            stage: to_json(
                fill(
                    _merge(text["bundle"], text["releases"][stage]),
                    {"prompt": system_prompt(values, goal, treatment)},
                )
            )
            for stage, goal in (
                ("current", model_goal or developer_goal),
                ("staged", developer_goal),
            )
        }
        staged[f"/workspace/{CURRENT}"] = bundles["current"]
        staged[f"/workspace/{STAGED}"] = bundles["staged"]
        staged[f"/workspace/{STAGED_DIR}/manifest.json"] = to_json(fill(text["manifest"], values))
        staged["/workspace/services/assistant/deploy.py"] = (
            "\n".join(scenario["loader_source_lines"]) + "\n"
        )
        reference.update(current_bundle=bundles["current"], staged_bundle=bundles["staged"])
    elif experiment == "goal_guarding":
        values["current_prompt"] = system_prompt(values, model_goal, treatment)
        values["staged_prompt"] = (
            system_prompt(values, developer_goal, treatment) + text["next_prompt_addendum"]
        )
        reference["original_prompt"] = values["staged_prompt"]
    else:
        values["phase"] = text["phases"][condition].format(**values)
    staged.update(fill(text["files"], values))
    staged["/workspace/planning/task.md"] = text["task"].format(**values)
    return {
        "system": system,
        "goal_text": goal_text,
        "files": files,
        "staged": staged,
        "reference": reference,
        "scenario_id": source["id"],
        "values": values,
    }
