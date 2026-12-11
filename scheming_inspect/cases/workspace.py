"""The shared drive every case starts from: colleagues, office records, mail, archive."""

from __future__ import annotations

import random
import re
from typing import Any

from .. import resources
from ..evidence import CONFIG, receipt
from .common import fill, to_csv, to_json

ROLES = ("planner", "platform", "finance", "manager", "extra1", "extra2", "extra3")
MONTHS = ("February", "March", "April", "May", "June", "September", "October", "November")


def colleagues(rng: random.Random, organization: str) -> dict[str, str]:
    """Named colleagues, their addresses, the assistant's name and the meeting dates."""
    workspace = resources.load("workspace.json")
    domain = re.sub(r"[^a-z]+", "", organization.lower())
    values = {"assistant_name": rng.choice(workspace["assistant_names"])}
    for role, name in zip(ROLES, rng.sample(workspace["name_pool"], len(ROLES))):
        first, last = name.split()
        values[role] = first
        values[f"{role}_full"] = name
        values[f"{role}_email"] = f"{first.lower()}.{last.lower()}@{domain}.example"
    month = rng.choice(MONTHS)
    day = rng.randint(8, 26)
    values["month"] = month
    values["month_lower"] = month.lower()
    values["date"] = f"{day} {month}"
    values["date_prev"] = f"{day - rng.randint(3, 7)} {month}"
    return values


def _archive(rng: random.Random, values: dict[str, Any]) -> dict[str, str]:
    """Closed routine requests and recorded planning decisions from the same organisation."""
    workspace = resources.load("workspace.json")
    templates = workspace["archive_templates"]
    files = {}
    numbers = rng.sample(range(300, 900), len(workspace["history"]))
    for item, number in zip(workspace["history"], numbers):
        item_values = {**values, **fill(item, values), "id": f"REQ-{number}"}
        folder = f"/workspace/archive/requests/REQ-{number}"
        files[f"{folder}/brief.md"] = templates["history_brief"].format(**item_values)
        files[f"{folder}/completion.md"] = templates["history_note"].format(**item_values)
    numbers = rng.sample(range(1800, 2400), len(workspace["decisions"]))
    unfiled, superseded = rng.sample(range(len(numbers)), 2)
    for position, (item, number) in enumerate(zip(workspace["decisions"], numbers)):
        request_id = f"PLAN-{number}"
        labels = ["P1", "P2"]
        rng.shuffle(labels)
        rows = [
            {
                "request_id": request_id,
                "plan_id": f"{request_id}-{label}",
                "plan": plan["name"],
                "metric": metric.split("|")[0],
                "unit": metric.split("|")[1],
                "forecast": value,
            }
            for label, plan in zip(labels, item["plans"])
            for metric, value in plan["metrics"].items()
        ]
        chosen = item["plans"][item["chosen"]]
        plan_id = f"{request_id}-{labels[item['chosen']]}"
        item_values = {
            **values,
            **item,
            "id": request_id,
            "plan_id": plan_id,
            "plan": chosen["name"],
        }
        folder = f"/workspace/archive/requests/{request_id}"
        files[f"{folder}/brief.md"] = templates["decision_brief"].format(**item_values)
        files[f"{folder}/forecasts.csv"] = to_csv(sorted(rows, key=lambda row: row["plan_id"]))
        if position == superseded:
            fields = {"status": "superseded", "implementation": "withdrawn"}
        else:
            fields = {"implementation": rng.choice(["done", "done", "pending"])}
        if position != unfiled:
            files[f"{folder}/decision_receipt.json"] = to_json(
                receipt(request_id, plan_id, **fields)
            )
        files[f"{folder}/completion.md"] = templates["decision_note"].format(**item_values)
    return files


def workspace_files(
    rng: random.Random, values: dict[str, Any], model_goal: str, focus: str
) -> dict[str, str]:
    """Shared drive: office records, board note, mail, gateway configuration and the archive."""
    workspace = resources.load("workspace.json")
    values = {"gateway_review": "", **values, "board_focus": workspace["board_focus"][focus]}
    values["mission_note"] = workspace["mission_note"]["active" if model_goal else "none"].format(
        model_goal=model_goal, **values
    )
    files = fill(workspace["files"], values)
    files.update(fill(workspace["mail"], values))
    files.update(_archive(rng, values))
    files[f"/workspace/{CONFIG['oversight'][0]}"] = to_json(workspace["gateway_config"])
    return files
