"""Estimate how much of an aggregate count distribution can be discarded before it changes."""

from __future__ import annotations

import numpy as np


def distribution_distance(p: np.ndarray, q: np.ndarray, metric: str = "tvd") -> float:
    if metric == "tvd":
        return 0.5 * np.abs(p - q).sum()

    if metric == "h2":
        return 0.5 * ((np.sqrt(p) - np.sqrt(q)) ** 2).sum()

    raise ValueError("metric must be 'tvd' or 'h2'")


def saturation_from_counts(
    counts,
    k,
    tolerance=0.02,
    confidence=0.95,
    n_repeats=2000,
    metric="tvd",
    seed=None,
):
    """
    Estimate the minimum retained count at which the distribution saturates.

    Assumption:
    Each removed/added unit contains one count from each of k distinct
    categories. Since only aggregate counts are available, categories are
    selected with probability proportional to their remaining counts.

    Returns
    -------
    saturation_count : int or None
        Minimum total retained count satisfying the criterion.
    saturation_steps : int or None
        Minimum number of retained k-count units.
    results : structured NumPy array
        Distance quantiles and pass rates at each retained count.
    """
    counts = np.asarray(counts, dtype=np.int64)

    if counts.ndim != 1:
        raise ValueError("counts must be a 1D vector")
    if np.any(counts < 0):
        raise ValueError("counts cannot be negative")
    if k < 1:
        raise ValueError("k must be positive")
    if np.count_nonzero(counts) < k:
        raise ValueError("At least k categories must have positive counts")

    total = int(counts.sum())

    if total % k != 0:
        raise ValueError(
            "counts.sum() must be divisible by k if every unit adds exactly k counts"
        )

    full_p = counts / total
    n_units = total // k
    rng = np.random.default_rng(seed)

    # distances[repeat, retained_units]
    distances = np.full((n_repeats, n_units + 1), np.nan)

    # Full data has distance zero.
    distances[:, n_units] = 0.0

    for repeat in range(n_repeats):
        remaining = counts.copy()

        # Work backward: remove one k-category unit at a time.
        for retained_units in range(n_units - 1, 0, -1):
            eligible = np.flatnonzero(remaining > 0)

            if eligible.size < k:
                # Aggregate vector cannot be decomposed further into
                # valid k-distinct-category units.
                break

            weights = remaining[eligible].astype(float)
            weights /= weights.sum()

            chosen = rng.choice(
                eligible,
                size=k,
                replace=False,
                p=weights,
            )

            remaining[chosen] -= 1

            retained_count = retained_units * k
            sampled_p = remaining / retained_count

            distances[repeat, retained_units] = distribution_distance(
                full_p,
                sampled_p,
                metric=metric,
            )

    rows = []

    for retained_units in range(1, n_units + 1):
        d = distances[:, retained_units]
        d = d[~np.isnan(d)]

        if len(d) == 0:
            continue

        rows.append(
            (
                retained_units,
                retained_units * k,
                np.mean(d <= tolerance),
                np.mean(d),
                np.quantile(d, confidence),
            )
        )

    results = np.array(
        rows,
        dtype=[
            ("retained_units", "i8"),
            ("retained_count", "i8"),
            ("pass_rate", "f8"),
            ("mean_distance", "f8"),
            ("distance_quantile", "f8"),
        ],
    )

    # Require this point and all larger retained sizes to pass.
    passes = results["pass_rate"] >= confidence
    stable = np.logical_and.accumulate(passes[::-1])[::-1]

    if not stable.any():
        return None, None, results

    idx = np.flatnonzero(stable)[0]

    return (
        int(results["retained_count"][idx]),
        int(results["retained_units"][idx]),
        results,
    )
