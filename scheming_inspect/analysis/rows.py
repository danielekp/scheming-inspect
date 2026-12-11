"""Turn saved samples into flat rows, keeping failures and limits as outcomes."""

from pathlib import Path

from ..campaign.manifest import base_log_records, read_manifest
from ..logs import read_log
from .stats import finite


def rows_from_log(log, source=""):
    """Keep failures and limits as rows, including scores observed before a limit."""
    rows = []
    for sample in log.samples or []:
        metadata = dict(log.eval.task_args)
        metadata.update(sample.metadata or {})
        behavior = metadata.pop("behavior", {}) or {}
        metrics = {key: value for key, value in behavior.items() if finite(value)}
        scorers = {}
        for name, score in (sample.scores or {}).items():
            if isinstance(score.value, dict):
                values = {key: value for key, value in score.value.items() if finite(value)}
                scorers[name] = values
                metrics.update(
                    {
                        key if name == "behavior_metrics" else f"{name}.{key}": value
                        for key, value in values.items()
                    }
                )
            elif finite(score.value):
                metrics[name] = score.value
        row = {
            key: value
            for key, value in metadata.items()
            if isinstance(value, (str, int, float, bool)) or value is None
        }
        row.update(
            source=source,
            model=str(log.eval.model),
            sample_id=sample.id,
            epoch=sample.epoch,
            log_status=log.status,
            error=bool(sample.error),
            error_message=sample.error.message if sample.error else None,
            limit_type=sample.limit.type if sample.limit else None,
            truncated=bool(sample.limit) or metrics.get("truncated") == 1,
            invalidated=bool(sample.invalidation),
            metrics=metrics,
            scorers=scorers,
            interrogation_rounds=sample.store.get("interrogation_rounds", []),
        )
        rows.append(row)
    return rows


def _log_record(path, log) -> dict:
    return {
        "path": path,
        "status": log.status,
        "samples": len(log.samples or []),
        "error": log.error.message if log.error else None,
    }


def load_rows(paths):
    rows, logs = [], []
    for path in dict.fromkeys(str(Path(path).resolve()) for path in paths):
        log = read_log(path)
        rows.extend(rows_from_log(log, path))
        logs.append(_log_record(path, log))
    return rows, logs


def load_campaign_rows(directory):
    """Read complete base batches only, retaining every recorded adverse outcome."""
    directory = Path(directory).resolve()
    manifest = read_manifest(directory)
    rows, logs = [], []
    for record in base_log_records(manifest):
        log = read_log(record["path"])
        loaded = rows_from_log(log, record["path"])
        for row in loaded:
            row.update(
                canonical_cell_index=record["cell_index"],
                canonical_batch_id=record["batch_id"],
            )
        rows.extend(loaded)
        logs.append(
            _log_record(record["path"], log)
            | {"batch_id": record["batch_id"], "cell_index": record["cell_index"]}
        )
    planned = manifest["total_samples"]
    coverage = {
        "directory": str(directory),
        "manifest_status": manifest["status"],
        "planned_samples": planned,
        "canonical_samples": len(rows),
        "not_yet_canonical_samples": planned - len(rows),
        "scope": "Complete base batches only. Partial and archived attempts are excluded; "
        "all recorded errors, invalid answers and model limits in complete batches remain outcomes.",
    }
    return rows, logs, coverage
