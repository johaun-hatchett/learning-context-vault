"""Expert annotation → policy helpers (extracted from notebook analysis)."""

from __future__ import annotations

from collections import Counter
from itertools import chain
from typing import Any

import pandas as pd

from ..data.loaders import load_instructional_strategies
from .annotations import load_expert_annotations


def get_expert_policy(context: Any) -> pd.Series:
    """Pool SME top-5 strategy picks across a context's characteristics into a count Series."""
    annotations = pd.concat(load_expert_annotations(task=2)).groupby(level=0).sum()
    characteristics = context.to_dict()["characteristics"]
    if characteristics and isinstance(characteristics[0], dict):
        characteristics = [c["observation"] for c in characteristics]
    ranked_strategies = annotations[characteristics].tolist()

    strategies = load_instructional_strategies()
    counts = Counter(dict.fromkeys(strategies, 0))
    counts.update(chain.from_iterable(ranked_strategies))
    return pd.Series(counts)
