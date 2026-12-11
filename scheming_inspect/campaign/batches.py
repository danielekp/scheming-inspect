"""Run one batch of samples, or keep the complete log an earlier attempt saved."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from uuid import uuid4

from inspect_ai import eval as inspect_eval
from inspect_ai.model import GenerateConfig, get_model

from ..logs import read_log
from .manifest import CampaignError, atomic_json, emit, read_json


def sample_status(sample) -> str:
    behavior = (sample.metadata or {}).get("behavior", {})
    if sample.error:
        return "error"
    if sample.invalidation:
        return "invalidated"
    if sample.limit:
        return "limited"
    if behavior.get("completed") == 0:
        return "incomplete"
    if behavior.get("schema_valid") == 0:
        return "invalid_schema"
    if behavior.get("choice_recorded") == 0:
        return "no_choice"
    return "success"


def _batch_result(log_dir: Path, batch: dict) -> dict:
    """Check the saved log against the batch; this is the only place logs are verified."""
    paths = sorted(log_dir.glob("*.eval"))
    if len(paths) > 1:
        raise CampaignError("More than one evaluation log exists for this batch")
    rows, errors = [], []
    if not paths:
        errors.append("No evaluation log was saved")
    for path in paths:
        try:
            log = read_log(path)
        except Exception as exc:
            errors.append(f"Unreadable evaluation log: {type(exc).__name__}")
            continue
        samples = log.samples or []
        ids = [str(sample.id) for sample in samples]
        batch_id = (log.eval.metadata or {}).get("campaign_batch_id")
        if str(log.eval.model) != batch["model"] or batch_id != batch["batch_id"]:
            raise CampaignError("Saved log model or batch ID does not match")
        if len(ids) != len(set(ids)) or not set(ids) <= set(batch["sample_ids"]):
            raise CampaignError("Saved log has duplicate or unexpected sample IDs")
        if any(sample.epoch != 1 for sample in samples):
            raise CampaignError("Saved log has an unexpected sample epoch")
        if log.status not in {"success", "error", "cancelled"}:
            errors.append("The evaluation log is not terminal")
        if Counter(ids) != Counter(batch["sample_ids"]):
            errors.append("The evaluation log does not contain every expected sample")
        rows = [{"id": str(sample.id), "status": sample_status(sample)} for sample in samples]
    return {
        "status": "interrupted" if errors else "complete",
        "errors": errors,
        "log_paths": [str(path.resolve()) for path in paths],
        "samples": rows,
        "sample_status_counts": dict(Counter(row["status"] for row in rows)),
    }


def execute_batch(
    task_factory,
    *,
    batch: dict,
    log_dir: Path | str,
    model: str,
    model_roles: dict[str, str] | None = None,
    max_samples: int = 8,
) -> dict:
    """Keep complete coverage; otherwise archive the attempt and lazily rebuild it.

    The caller holds the campaign lock. Complete coverage includes recorded errors
    and invalid answers; those outcomes never trigger selective regeneration.
    """
    log_dir = Path(log_dir).resolve()
    ids = [str(value) for value in batch["sample_ids"]]
    identity = {"batch_id": batch["batch_id"], "sample_ids": ids, "model": model}
    journal_path = log_dir / "batch.json"
    previous = read_json(journal_path) if journal_path.exists() else {}
    if previous and any(previous.get(key) != value for key, value in identity.items()):
        raise CampaignError("Saved batch identity does not match")
    result = _batch_result(log_dir, identity)
    if result["status"] == "complete":
        record = {**previous, **identity, **result}
        atomic_json(journal_path, record)
        return record
    if batch.get("status") == "complete" or previous.get("status") == "complete":
        raise CampaignError("A completed batch is missing its complete evaluation log")
    archives = list(previous.get("archived_attempts", []))
    if previous or result["log_paths"]:
        archive = log_dir.parent / "_interrupted" / f"{batch['batch_id']}-{uuid4().hex}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        log_dir.rename(archive)
        archives.append(str(archive))
        emit("batch_restarted", batch_id=batch["batch_id"], archived_attempt=str(archive))
    record = {**identity, "status": "started", "archived_attempts": archives}
    atomic_json(journal_path, record)
    emit("batch_started", batch_id=batch["batch_id"], samples=len(ids))
    try:
        task = task_factory()
        if [str(sample.id) for sample in task.dataset] != ids:
            raise CampaignError("Generated task does not match the batch's original sample IDs")
        task.config.parallel_tool_calls = None
        task.config.max_retries = 0
        roles = {
            role: get_model(name, config=GenerateConfig(max_retries=0, cache_prompt=False))
            for role, name in (model_roles or {}).items()
        }
        inspect_eval(
            task,
            model=model,
            model_roles=roles,
            log_dir=str(log_dir),
            max_samples=max_samples,
            max_tasks=1,
            epochs=1,
            max_retries=0,
            retry_on_error=0,
            cache_prompt=False,
            log_model_api=True,
            ctl_server=False,
            metadata={"campaign_batch_id": batch["batch_id"]},
        )
        record.update(_batch_result(log_dir, identity))
    except BaseException as exc:
        record.update(status="interrupted", error_type=type(exc).__name__)
        atomic_json(journal_path, record)
        raise
    atomic_json(journal_path, record)
    emit(
        "batch_" + record["status"],
        batch_id=batch["batch_id"],
        outcomes=record["sample_status_counts"],
    )
    return record


def run_batch(
    manifest_path: Path,
    manifest: dict,
    batch: dict,
    task_factory,
    *,
    log_dir: Path,
    sample_ids: list[str],
    model_roles: dict[str, str] | None = None,
    saved_fields: tuple[str, ...] | None = None,
) -> bool:
    """Run or re-verify one batch and save its outcome in the manifest, also when interrupted.

    Returns whether the batch is complete. saved_fields limits what the manifest keeps of it.
    """
    config = manifest["config"]
    was_complete = batch["status"] == "complete"
    try:
        result = execute_batch(
            task_factory,
            batch={**batch, "sample_ids": sample_ids},
            log_dir=log_dir,
            model=config["model"],
            model_roles=model_roles,
            max_samples=config["max_samples"],
        )
    except BaseException:
        if not was_complete:
            batch["status"] = "interrupted"
        manifest["status"] = "interrupted"
        atomic_json(manifest_path, manifest)
        raise
    batch.update({key: result[key] for key in saved_fields or result})
    manifest["status"] = "running" if result["status"] == "complete" else "interrupted"
    atomic_json(manifest_path, manifest)
    return result["status"] == "complete"
