"""Summarise saved logs into summary.json, samples.csv and optional plots."""

import argparse
import csv
import json
from pathlib import Path

from ..arguments import positive_int
from ..logs import eval_paths
from .plots import save_plots
from .rows import load_campaign_rows, load_rows
from .summaries import summarize


def export(rows, summary, out, plots=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
    flat = [
        {
            **{
                key: json.dumps(value) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
                if key != "metrics"
            },
            **{f"metric.{key}": value for key, value in row.get("metrics", {}).items()},
        }
        for row in rows
    ]
    columns = sorted({key for row in flat for key in row})
    with (out / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    if plots:
        save_plots(summary, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*")
    parser.add_argument(
        "--campaign-dir", type=Path, help="Use canonical base selections from a campaign manifest."
    )
    parser.add_argument("--out", default="analysis")
    parser.add_argument("--draws", type=positive_int, default=5000)
    parser.add_argument("--holm", action="store_true")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args(argv)
    campaign_audit = None
    if args.campaign_dir:
        if args.logs:
            parser.error(
                "Choose --campaign-dir or positional logs; combining them would duplicate outcomes"
            )
        rows, logs, campaign_audit = load_campaign_rows(args.campaign_dir)
    else:
        paths = eval_paths(args.logs)
        if not paths:
            parser.error("Provide .eval logs or --campaign-dir")
        rows, logs = load_rows(paths)
    summary = summarize(rows, args.draws, args.holm)
    summary["logs"] = logs
    if campaign_audit is not None:
        summary["campaign"] = campaign_audit
    export(rows, summary, args.out, args.plots)
    print(json.dumps(dict(output=str(Path(args.out).resolve()), logs=len(logs), samples=len(rows))))
