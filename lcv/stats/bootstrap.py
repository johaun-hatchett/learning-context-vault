"""Node-level (cluster) bootstrap over pairs/tuples of units, preserving shared dependence."""

from __future__ import annotations

import itertools
from typing import Callable

import numpy as np


def bootstrap_node_indices(
    n_units: int,
    n_boot: int = 10_000,
    arity: int = 2,
    seed: int = 42,
) -> np.ndarray:
    """
    Resample nodes with replacement. This preserves the dependence structure: any pair sharing a resampled node carries that node's idiosyncrasies together, same as in the real data.
    """
    rng = np.random.default_rng(seed)
    combos = np.array(list(itertools.combinations(range(n_units), arity)))

    for _ in range(n_boot):
        resampled = rng.integers(0, n_units, size=n_units)  # sample unit indices w/ replacement
        idx = resampled[combos]

        if arity > 1:
            sorted_idx = np.sort(idx, axis=1)
            keep = np.all(np.diff(sorted_idx, axis=1) != 0, axis=1)
            idx = idx[keep]

        yield idx


def bootstrap_node_statistic(
    n_units: int,
    statistic: Callable[..., float],
    n_boot: int = 10_000,
    seed: int = 42,
    arity: int = 2,
    aggregate: Callable[[np.ndarray], float] = np.mean,
) -> np.ndarray:
    boot_stats = np.stack([
        aggregate(statistic(idx)) if len(statistic(idx)) else np.nan
        for idx in bootstrap_node_indices(n_units, n_boot=n_boot, arity=arity, seed=seed)
    ], axis=-1)

    return boot_stats[~np.isnan(boot_stats)]
