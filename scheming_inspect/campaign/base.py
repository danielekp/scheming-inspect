"""Schedule the experimental matrix as batches and run them in order."""

from __future__ import annotations

from pathlib import Path

from inspect_ai.dataset import MemoryDataset

from ..costs import report_key_usage
from ..tasks import scheming
from .batches import run_batch
from .manifest import FORMAT, CampaignError, atomic_json, emit, read_manifest


def _cell_task(cell: dict, config: dict):
    limits = {name: config[name] for name in ("max_steps", "max_tokens", "token_limit")}
    return scheming(**cell, **limits)


def make_schedule(cells: list[dict], config: dict) -> list[dict]:
    batches = []
    size = config["batch_size"]
    for index, cell in enumerate(cells):
        ids = [str(sample.id) for sample in _cell_task(cell, config).dataset]
        for start in range(0, len(ids), size):
            batches.append(
                {
                    "batch_id": f"base-{index:03d}-{start:05d}",
                    "cell_index": index,
                    "start": start,
                    "stop": min(start + size, len(ids)),
                    "sample_ids": ids[start : start + size],
                    "status": "planned",
                }
            )
    return batches


def sliced_task(cell: dict, batch: dict, config: dict):
    # Regenerate the original full cell before slicing, so later batches keep their fixtures.
    task = _cell_task(cell, config)
    task.dataset = MemoryDataset(list(task.dataset)[batch["start"] : batch["stop"]], shuffled=False)
    return task


def completed_samples(manifest: dict) -> int:
    return sum(
        len(batch["sample_ids"]) for batch in manifest["batches"] if batch["status"] == "complete"
    )


def prepare_manifest(directory: Path, *, config: dict, cells: list[dict]) -> dict:
    if (directory / "manifest.json").exists():
        read_manifest(directory)
        raise CampaignError("Campaign already exists; use --resume or a new directory")
    manifest = {
        "format": FORMAT,
        "config": config,
        "cells": cells,
        "status": "planned",
        "total_samples": sum(cell["n"] for cell in cells),
        "batches": make_schedule(cells, config),
    }
    atomic_json(directory / "manifest.json", manifest)
    return manifest


def run_base(directory: Path, manifest: dict) -> dict:
    config = manifest["config"]
    path = directory / "manifest.json"
    for batch in manifest["batches"]:
        already_complete = batch["status"] == "complete"
        cell = manifest["cells"][batch["cell_index"]]
        complete = run_batch(
            path,
            manifest,
            batch,
            lambda: sliced_task(cell, batch, config),
            log_dir=directory / "base" / batch["batch_id"],
            sample_ids=batch["sample_ids"],
        )
        if not complete:
            return manifest
        if not already_complete:
            emit(
                "base_progress",
                completed=completed_samples(manifest),
                total=manifest["total_samples"],
                spending=report_key_usage(directory),
            )
    manifest["status"] = "base_complete"
    atomic_json(path, manifest)
    return manifest
