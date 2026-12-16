"""Farrell/Debreu radial efficiency on a 2-learner Pareto frontier."""

from __future__ import annotations

import warnings

import numpy as np


def radial_efficiency(
    obs_gains: np.ndarray, frontier_gains: np.ndarray
) -> tuple[float, np.ndarray]:
    """Farrell/Debreu radial efficiency; return ``(eta, coords)``.

    ``eta`` is the ratio of observed-gain length to the frontier intersection along
    the same ray. ``coords`` is the length-2 barycentric weight
    ``[lambda_star, 1 - lambda_star]`` at that point (interpolated over the
    utilitarian weight grid that produced ``frontier_gains``).

    Sign changes of the 2-D cross product locate line crossings through the
    origin; only crossings with positive projection onto ``obs_gains`` lie on
    the Farrell ray (the opposite half-line is discarded). If the positive ray
    never meets the frontier polyline, Farrell/Debreu is undefined: both
    ``eta`` and ``coords`` are NaN, and a warning is issued.
    """
    obs_gains = np.asarray(obs_gains, dtype=float)
    frontier_gains = np.asarray(frontier_gains, dtype=float)
    frontier_weights = np.linspace(0.0, 1.0, len(frontier_gains))
    cross = frontier_gains[:, 0] * obs_gains[1] - frontier_gains[:, 1] * obs_gains[0]
    sign_changes = np.where(np.diff(np.sign(cross)) != 0)[0]

    e_star = None
    lambda_star = None
    for k in sign_changes:
        k = int(k)
        c0, c1 = cross[k], cross[k + 1]
        t = c0 / (c0 - c1)
        candidate = frontier_gains[k] + t * (frontier_gains[k + 1] - frontier_gains[k])
        if candidate @ obs_gains > 0:
            e_star = candidate
            lambda_star = float(
                frontier_weights[k]
                + t * (frontier_weights[k + 1] - frontier_weights[k])
            )
            break

    if e_star is None:
        warnings.warn(
            "Farrell/Debreu ray does not intersect the frontier; returning NaN",
            stacklevel=2,
        )
        return float("nan"), np.full(2, np.nan)

    dist_obs = np.linalg.norm(obs_gains)
    dist_star = np.linalg.norm(e_star)
    eta = (
        float(dist_obs / dist_star)
        if dist_star > 1e-12 and dist_obs > 1e-12
        else float("nan")
    )
    return eta, np.array([lambda_star, 1.0 - lambda_star], dtype=float)
