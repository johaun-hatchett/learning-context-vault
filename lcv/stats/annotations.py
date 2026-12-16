from __future__ import annotations

import ast
from pathlib import Path
from typing import Literal

import pandas as pd

from .._paths import asset_path


def annotations_root() -> Path:
    return asset_path("annotations")


def load_expert_annotations(task: Literal[1, 2, 3]) -> list[pd.Series]:
    def load_annotation(path: Path) -> pd.Series:
        df = pd.read_csv(path)

        if task == 1:
            return df.set_index("Strategy")["Relative Emphasis"]
        if task == 2:
            df["Top 5 Strategies"] = df["Top 5 Strategies"].apply(ast.literal_eval)
            return df.set_index("Learner Characteristic")["Top 5 Strategies"]
        if task == 3:
            return df.set_index("Learner Characteristic")["Impact"]

        raise ValueError(f"Invalid task: {task}")

    path = annotations_root() / f"task{task}"
    return [load_annotation(p) for p in sorted(path.glob("*.csv"))]
