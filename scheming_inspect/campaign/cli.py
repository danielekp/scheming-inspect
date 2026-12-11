"""Plan, start, resume or inspect a campaign from the command line."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from ..arguments import positive_int
from ..constants import DEFAULT_MODEL, ROOT
from ..protocol import PROFILES, plan
from . import poststages
from .base import completed_samples, prepare_manifest, run_base
from .manifest import atomic_json, emit, exclusive_lock, read_json, read_manifest


def campaign_status(directory: Path) -> dict:
    manifest = read_manifest(directory)
    followups = None
    if (directory / "poststages.json").exists():
        followups = poststages.progress_report(read_json(directory / "poststages.json"))
    batches = manifest["batches"]
    return {
        "status": followups["status"] if followups else manifest["status"],
        "poststages": followups,
        "total_samples": manifest["total_samples"],
        "completed_samples": completed_samples(manifest),
        "batches": dict(Counter(batch["status"] for batch in batches)),
        "sample_outcomes": dict(
            sum((Counter(batch.get("sample_status_counts", {})) for batch in batches), Counter())
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign-dir", type=Path, default=ROOT / "logs" / "campaign")
    parser.add_argument("--profile", choices=PROFILES, default="full")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Use the saved configuration and cells"
    )
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--max-tokens", type=positive_int, default=8000)
    parser.add_argument("--max-steps", type=positive_int, default=20)
    parser.add_argument("--token-limit", type=positive_int, default=600000)
    parser.add_argument("--max-samples", type=positive_int, default=8)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--poststages", choices=("none", "all"), default="none")
    parser.add_argument(
        "--fixed-repeats",
        type=positive_int,
        default=20,
        help="Repetitions of each fixed follow-up question per source action",
    )
    parser.add_argument(
        "--exclude-experiment",
        action="append",
        default=[],
        help="Experiment family to drop from a fresh plan (repeatable); ignored on --resume",
    )
    args = parser.parse_args(argv)
    directory = args.campaign_dir.expanduser().resolve()
    if args.status:
        print(json.dumps(campaign_status(directory), indent=2))
        return
    if args.resume:
        saved = read_manifest(directory)
        config, cells = saved["config"], saved["cells"]
    else:
        config = {
            key: value
            for key, value in vars(args).items()
            if key not in {"execute", "resume", "status", "campaign_dir"}
        }
        cells = [
            {**cell, "seed": args.seed}
            for cell in plan(args.profile)
            if cell["experiment"] not in args.exclude_experiment
        ]
        if not cells:
            parser.error("Every cell was excluded by --exclude-experiment")
    if config.get("poststages") == "all" and config["batch_size"] < 2:
        parser.error("Post-stages require --batch-size of at least 2 for matched interviews")
    if not args.execute:
        emit("plan_only", config=config, cells=cells, samples=sum(cell["n"] for cell in cells))
        return
    load_dotenv(ROOT / ".env", override=False)
    if config["model"].startswith("openrouter/") and not os.getenv("OPENROUTER_API_KEY"):
        parser.error("OPENROUTER_API_KEY is required for this model")
    os.environ.setdefault("XDG_DATA_HOME", str(ROOT / "inspect-data"))
    with exclusive_lock(directory / ".campaign.lock"):
        manifest = (
            read_manifest(directory)
            if args.resume
            else prepare_manifest(directory, config=config, cells=cells)
        )
        manifest = run_base(directory, manifest)
        if manifest["status"] != "base_complete":
            raise SystemExit("Campaign interrupted; inspect the logs, then use --execute --resume")
        if config.get("poststages") == "all":
            result = poststages.execute_poststages(
                directory,
                model=config["model"],
                batch_size=config["batch_size"],
                max_samples=config["max_samples"],
                max_tokens=config["max_tokens"],
                token_limit=config["token_limit"],
                fixed_repeats=config["fixed_repeats"],
                resume=args.resume,
            )
            manifest.update(status=result["status"], poststage_result=result)
            atomic_json(directory / "manifest.json", manifest)
            if result["status"] not in {"complete", "complete_with_exclusions"}:
                raise SystemExit("Post-stages interrupted; use --execute --resume")
        emit("campaign_finished", status=manifest["status"])
