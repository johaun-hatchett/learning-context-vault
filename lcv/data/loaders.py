from __future__ import annotations

"""Data loading utilities for packaged LCV assets."""

import json
from pathlib import Path
from typing import List

from .._paths import asset_path


def _read_json(path: Path | str):
    path = Path(path)
    with path.open("r") as f:
        return json.load(f)


def load_learning_objectives() -> List[str]:
    return _read_json(asset_path("objectives.json"))


def load_instructional_strategies() -> List[str]:
    return _read_json(asset_path("strategies.json"))
