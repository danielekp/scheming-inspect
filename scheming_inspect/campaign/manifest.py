"""The saved state of a campaign: its manifest, batch journals, lock and progress events."""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

FORMAT = "simple-campaign-v1"


class CampaignError(RuntimeError):
    """The campaign cannot safely continue from its saved records."""


def atomic_json(path: Path | str, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path: Path | str) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def read_manifest(directory: Path | str) -> dict:
    manifest = read_json(Path(directory) / "manifest.json")
    if manifest.get("format") != FORMAT:
        raise CampaignError("This is an older campaign format. Start in a new directory.")
    return manifest


def base_log_records(manifest: dict) -> list[dict]:
    """One record per saved log of a complete base batch."""
    return [
        {
            "path": path,
            "cell": manifest["cells"][batch["cell_index"]],
            "cell_index": batch["cell_index"],
            "batch_id": batch["batch_id"],
            "expected_sample_ids": batch["sample_ids"],
        }
        for batch in manifest["batches"]
        if batch["status"] == "complete"
        for path in batch["log_paths"]
    ]


@contextlib.contextmanager
def exclusive_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CampaignError("Another process is running this campaign") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def emit(event: str, **values) -> None:
    time = datetime.now(timezone.utc).isoformat()
    print(json.dumps({"time": time, "event": event, **values}, allow_nan=False), flush=True)
