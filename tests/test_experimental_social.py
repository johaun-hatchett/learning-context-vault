"""Smoke tests for lcv.experimental.social compromise pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from lcv import PolicyTensor
from lcv.estimate.tensor import all_observed
from lcv.experimental.social import compromise_policies, make_compromise_solver, radial_efficiency


def _simplex(n: int, rng: np.random.Generator) -> np.ndarray:
    x = rng.random(n)
    return x / x.sum()


def test_radial_efficiency_on_ray():
    frontier = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    obs = np.array([0.25, 0.25])
    eta, coords = radial_efficiency(obs, frontier)
    assert eta == pytest.approx(0.5, abs=1e-6)
    assert coords.shape == (2,)
    assert coords.sum() == pytest.approx(1.0)
    assert np.all(coords >= 0.0) and np.all(coords <= 1.0)


def test_radial_efficiency_skips_opposite_ray():
    """Frontier can cross the line through the origin on the opposite half-ray first.

    Taking that crossing yields a spurious θ; the positive-ray crossing is the
    Farrell/Debreu intersection.
    """
    frontier = np.array(
        [
            [-1.0, 0.5],
            [-0.5, -0.8],
            [0.8, 0.9],
            [1.0, 0.0],
        ]
    )
    obs = np.array([0.3, 0.3])
    eta, coords = radial_efficiency(obs, frontier)
    # Positive-ray intersection at (0.475, 0.475): θ = ‖obs‖ / ‖e*‖ ≈ 0.6316
    assert eta == pytest.approx(0.631578947368421, abs=1e-6)
    assert eta <= 1.0
    assert coords.sum() == pytest.approx(1.0)


def test_radial_efficiency_undefined_when_ray_misses_frontier():
    """No positive-ray crossing → Farrell/Debreu is undefined (NaN), not a fallback."""
    # Frontier entirely in the left half-plane; ray through (1, 0) never hits it.
    frontier = np.array([[-1.0, 1.0], [-0.5, 0.0], [-1.0, -1.0]])
    obs = np.array([1.0, 0.0])
    with pytest.warns(UserWarning, match="does not intersect"):
        eta, coords = radial_efficiency(obs, frontier)
    assert np.isnan(eta)
    assert coords.shape == (2,)
    assert np.all(np.isnan(coords))


def test_compromise_policies_accepts_policy_tensor():
    rng = np.random.default_rng(0)
    S = 5
    n = 3
    support = np.array([f"s{i}" for i in range(S)])
    baseline = _simplex(S, rng)
    individual = np.stack([_simplex(S, rng) for _ in range(n)])
    group = np.zeros((n, n, S))
    observed = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            group[i, j] = 0.5 * individual[i] + 0.5 * individual[j]
            observed[i, j] = True

    individual_t = PolicyTensor(
        probs=individual,
        support=support,
        observed=all_observed((n,)),
        pseudocount=0.0,
        total_counts=np.ones((n, 1)),
    )
    group_t = PolicyTensor(
        probs=group,
        support=support,
        observed=observed,
        pseudocount=0.0,
        total_counts=np.ones((n, n, 1)),
    )
    baseline_t = PolicyTensor(
        probs=baseline,
        support=support,
        observed=np.asarray(True),
        pseudocount=0.0,
        total_counts=np.ones((1,)),
    )

    result = compromise_policies(
        individual_t,
        group_t,
        baseline=baseline_t,
        methods=("util", "ks"),
        require_ir=False,
        autosave=False,
        overwrite=True,
    )
    assert result.solutions.shape == (n, n, S, 2)
    assert result.losses.shape == (n, n, 2)
    assert np.all(np.isnan(result.solutions[np.eye(n, dtype=bool)]))
    assert np.all(np.isfinite(result.solutions[observed]))
    summary = result.summary()
    assert list(summary.loss.index) == ["util", "ks"]
    assert list(summary.overall_win.index) == ["util", "ks"]
    assert {"estimate", "se", "ci"}.issubset(summary.loss.columns)
    assert list(summary.pairwise_win.index.names) == ["method", "opponent"]


def test_make_compromise_solver_and_solve():
    rng = np.random.default_rng(1)
    S = 4
    individual = np.stack([_simplex(S, rng), _simplex(S, rng)])
    baseline = _simplex(S, rng)
    solver = make_compromise_solver(individual, baseline)
    policy = solver.solve(method="util", require_ir=False)
    assert policy.shape == (S,)
    assert policy.sum() == pytest.approx(1.0, abs=1e-8)
