"""Read saved Inspect logs."""

from pathlib import Path

from inspect_ai.log import EvalLog, read_eval_log


def read_log(path: Path | str) -> EvalLog:
    path = Path(path)
    with path.open("rb") as stream:
        return read_eval_log(stream, format="json" if path.suffix == ".json" else "eval")


def eval_paths(paths) -> list[Path]:
    """The given log files, with each directory replaced by the .eval files under it."""
    found = []
    for path in map(Path, paths):
        found += sorted(path.rglob("*.eval")) if path.is_dir() else [path]
    return list(dict.fromkeys(found))
