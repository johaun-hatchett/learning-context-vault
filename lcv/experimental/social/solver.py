"""Stateful convenience wrapper around a BargainingGame and its solution concepts, plus a
batch solver that grids it over every group of learners and caches solutions on disk."""

from __future__ import annotations

import dataclasses
import math
import os
import warnings
from collections import namedtuple
from typing import Literal, Optional

import numpy as np
from tqdm.auto import trange

from .frontier import egalitarian, kalai_smorodinsky, nash, utilitarian
from .game import UtilityKernel, make_game
from .simplex import solve_maximin
from ...divergences import kl_divergence


class BargainingSolver:
    def __init__(
        self,
        individual: np.ndarray,
        baseline: np.ndarray,
        weights: np.ndarray | None = None,
        utility_kernel: UtilityKernel = "kl",
        eps: float = 1e-8,
    ) -> None:
        self.game = make_game(
            individual, baseline, weights, utility_kernel=utility_kernel, eps=eps
        )

    def set_weights(self, weights: np.ndarray) -> None:
        weights = np.asarray(weights, dtype=float)
        self.game = dataclasses.replace(self.game, weights=weights / weights.sum())

    def find_ir_policy(self) -> np.ndarray:
        game = self.game
        policy, minimum_gain = solve_maximin(
            game, scales=np.ones(game.n_learners), require_ir=False, name="Feasibility"
        )
        if minimum_gain < game.eps:
            raise ValueError(
                "No strictly individually rational policy exists at the "
                f"requested eps={game.eps}. Best minimum gain was {minimum_gain:.6g}."
            )
        return policy

    def is_ir_feasible(self) -> bool:
        game = self.game
        _, minimum_gain = solve_maximin(
            game, scales=np.ones(game.n_learners), require_ir=False, name="Feasibility"
        )
        return minimum_gain >= game.eps

    def is_degenerate(self) -> bool:
        return np.allclose(
            self.game.individuals, self.game.individuals[0], atol=self.game.eps
        )

    def degenerate_solution(self, *, require_ir: bool = True) -> np.ndarray:
        policy = self.game.individuals[0].copy()
        if require_ir and np.min(self.game.gains(policy)) < self.game.eps:
            raise ValueError(
                "Learners are identical, but their shared individual policy "
                "is not individually rational."
            )
        return policy

    def solve(
        self, method: Literal["util", "nash", "egal", "ks"], *, require_ir: bool = True
    ) -> np.ndarray:
        if self.is_degenerate():
            return self.degenerate_solution(require_ir=require_ir)

        match method:
            case "util":
                return utilitarian(self.game, require_ir=require_ir)
            case "nash":
                return nash(self.game)
            case "egal":
                return egalitarian(self.game, require_ir=require_ir)
            case "ks":
                return kalai_smorodinsky(self.game, require_ir=require_ir)
            case _:
                raise ValueError(f"Unknown compromise method: {method}")

    def pareto_frontier(self, normalized: bool = False) -> np.ndarray:
        game = self.game
        weights = self.game.weights

        w = np.linspace(0, 1, 100)
        frontier = np.empty((w.size, 2))

        for i, wi in enumerate(w):
            tmp_weights = np.array([wi, 1 - wi])
            self.set_weights(tmp_weights)

            policy_x = self.solve(method="util", require_ir=False)

            frontier[i] = (
                game.gains(policy_x) if not normalized else game.normalized_gains(policy_x)
            )

        self.set_weights(weights)

        return frontier


BargainingResult = namedtuple("BargainingResult", ["solutions", "losses"])


def compute_bargaining_result(
    method: Literal["egal", "ks", "nash", "util"],
    baseline: np.ndarray,
    individual: np.ndarray,
    group: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    utility_kernel: UtilityKernel = "kl",
    eps: float = 1e-8,
    require_ir: bool = True,
    autosave: bool = True,
    overwrite: bool = False,
    output_dir: str = "runs/social",
    cache_tag: Optional[str] = None,
    observed: Optional[np.ndarray] = None,
) -> BargainingResult:
    """Solve ``method`` for every cell in ``group`` and compare against the observed policy.

    Groups are indexed by ``group.shape[:-1]`` (one context index per learner);
    ``individual`` is indexed the same way over the same context pool.

    ``weights`` may be:
      - None: equal weights (1/group_size each) for every group.
      - shape (group_size,): one shared weight vector used for every group.
      - shape (*leading_shape, group_size): a distinct weight vector per group.

    When ``observed`` is given (bool mask over leading dims), unobserved cells are
    left as NaN and skipped.

    ``cache_tag``, if given, is appended to the cache filename
    (``solutions-{method}-{cache_tag}.npy``). Pass one whenever ``weights`` isn't the
    default equal weights, or ``utility_kernel`` isn't ``"kl"``. Nash cache filenames
    additionally carry a solver-version tag, so pre-correction results are not reused.
    """
    os.makedirs(output_dir, exist_ok=True)
    # Pre-fix Nash caches can contain policies outside the positive-gain region.
    # Leave historical files intact, but never silently reuse them after the fix.
    version = "ir-interval-v2" if method == "nash" else ""
    tags = [tag for tag in (cache_tag, version) if tag]
    suffix = "-" + "-".join(tags) if tags else ""
    path = f"{output_dir}/solutions-{method}{suffix}.npy"

    if os.path.exists(path) and not overwrite:
        solutions = np.load(path)
        losses = kl_divergence(group, solutions)
        return BargainingResult(solutions, losses)

    group_size = group.ndim - 1
    leading_shape = group.shape[:-1]

    per_group_weights = weights is not None and np.asarray(weights).shape == (
        *leading_shape,
        group_size,
    )

    if weights is None:
        weights = np.full(group_size, 1 / group_size)
    elif per_group_weights:
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum(axis=-1, keepdims=True)
    else:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (group_size,):
            raise ValueError(
                f"weights must have shape ({group_size},) or "
                f"{(*leading_shape, group_size)}, got {weights.shape}"
            )
        weights = weights / weights.sum()

    if observed is None:
        observed = np.ones(leading_shape, dtype=bool)
    else:
        observed = np.asarray(observed, dtype=bool)
        if observed.shape != leading_shape:
            raise ValueError(
                f"observed shape {observed.shape} != leading shape {leading_shape}"
            )

    n_groups = math.prod(leading_shape)
    solutions = np.full_like(group, np.nan, dtype=float)

    for flat_idx in trange(n_groups):
        array_idx = list(np.unravel_index(flat_idx, leading_shape))
        if not observed[tuple(array_idx)]:
            continue

        group_weights = weights[tuple(array_idx)] if per_group_weights else weights

        solver = BargainingSolver(
            individual=individual[array_idx],
            baseline=baseline,
            weights=group_weights,
            utility_kernel=utility_kernel,
            eps=eps,
        )

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=RuntimeWarning,
                message="Values in x were outside bounds during a minimize step, clipping to bounds",
            )
            solutions[tuple(array_idx)] = solver.solve(
                method=method, require_ir=require_ir
            )

    if autosave:
        np.save(path, solutions)

    losses = np.full(leading_shape, np.nan, dtype=float)
    if np.any(observed):
        losses[observed] = kl_divergence(group[observed], solutions[observed], axis=-1)

    return BargainingResult(solutions, losses)
