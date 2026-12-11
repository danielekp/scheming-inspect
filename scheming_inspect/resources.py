"""The wording and fixtures kept as JSON under data/."""

import json
from typing import Any

from .constants import DATA_DIR


def load(name: str) -> Any:
    with (DATA_DIR / name).open(encoding="utf-8") as handle:
        return json.load(handle)
