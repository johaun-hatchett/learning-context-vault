"""Friendly multi-learner compromise pipeline.

Mirrors ``estimate_policies``: pass individual + group (+ baseline) policies,
get solution concepts, losses, and summary stats without hand-wiring
``BargainingSolver``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence

import numpy as np

from ...estimate.tensor import CountTensor, PolicyTensor
from .analysis import (
    CompromiseSummary,
    aggregate_goodness_of_fit,
    compute_summary,
    get_distinct_mask,
    optimize_weights,
)
from .efficiency import radial_efficiency
from .game import UtilityKernel
from .solver import BargainingSolver, compute_bargaining_result

MethodName = Literal["util", "nash", "egal", "ks"]
DEFAULT_METHODS: tuple[MethodName, ...] = ("util", "nash", "ks", "egal")

PolicyLike = CountTensor | PolicyTensor | np.ndarray


def _as_probs(x: PolicyLike, *, name: str) -> np.ndarray:
    """Coerce CountTensor / PolicyTensor / ndarray to a probability array."""
    if isinstance(x, CountTensor):
        return np.asarray(x.normalize(pseudocount=0.0).probs, dtype=float)
    if isinstance(x, PolicyTensor):
        return np.asarray(x.probs, dtype=float)
    arr = np.asarray(x, dtype=float)
    if arr.ndim < 1:
        raise ValueError(f"{name} must be at least 1-D, got shape {arr.shape}")
    return arr


def _observed_mask(x: PolicyLike, leading_shape: tuple[int, ...]) -> np.ndarray | None:
    if isinstance(x, (CountTensor, PolicyTensor)):
        obs = np.asarray(x.observed, dtype=bool)
        if obs.shape == leading_shape:
            return obs
        if obs.shape == () and not leading_shape:
            return obs
    return None


@dataclass
class CompromiseResult:
    """Multi-method compromise solutions over a group policy grid."""

    solutions: np.ndarray  # (*leading, S, n_methods)
    losses: np.ndarray  # (*leading, n_methods)
    methods: tuple[str, ...]
    observed: np.ndarray  # bool mask over leading dims

    def summary(self, *, distinct: bool = True) -> CompromiseSummary:
        """Jackknife mean-loss / win-rate table over observed (and optionally distinct) cells."""
        mask = self.observed.copy()
        if distinct:
            mask &= get_distinct_mask(self.losses, drop_last_dim=True)
        return compute_summary(self.losses, list(self.methods), edges=mask)

    def solutions_for(self, method: str) -> np.ndarray:
        try:
            idx = self.methods.index(method)
        except ValueError as exc:
            raise KeyError(f"method {method!r} not in {self.methods}") from exc
        return self.solutions[..., idx]


def compromise_policies(
    individual: PolicyLike,
    group: PolicyLike,
    baseline: PolicyLike,
    *,
    methods: Sequence[MethodName] = DEFAULT_METHODS,
    weights: np.ndarray | None = None,
    utility_kernel: UtilityKernel = "kl",
    eps: float = 1e-8,
    require_ir: bool = True,
    autosave: bool = True,
    overwrite: bool = False,
    output_dir: str = "runs/social",
    cache_tag: Optional[str] = None,
) -> CompromiseResult:
    """Solve compromise solution concepts for every observed group cell.

    Parameters
    ----------
    individual
        Per-learner policies, shape ``(n, S)``.
    group
        Observed multi-learner policies, shape ``(n, …, S)`` (e.g. pairs ``(n, n, S)``).
    baseline
        Objective-only / null policy, shape ``(S,)``.
    methods
        Solution concepts to solve (default: util, nash, ks, egal).

    Returns
    -------
    CompromiseResult
        Stacked ``solutions`` / ``losses`` with trailing method axis, plus ``summary()``.
    """
    individual_arr = _as_probs(individual, name="individual")
    group_arr = _as_probs(group, name="group")
    baseline_arr = _as_probs(baseline, name="baseline")

    if individual_arr.ndim != 2:
        raise ValueError(
            f"individual must have shape (n, S), got {individual_arr.shape}"
        )
    if baseline_arr.ndim != 1:
        raise ValueError(f"baseline must have shape (S,), got {baseline_arr.shape}")
    if group_arr.shape[-1] != individual_arr.shape[-1]:
        raise ValueError(
            f"group last axis {group_arr.shape[-1]} != individual "
            f"{individual_arr.shape[-1]}"
        )
    if baseline_arr.shape[0] != individual_arr.shape[-1]:
        raise ValueError(
            f"baseline length {baseline_arr.shape[0]} != S={individual_arr.shape[-1]}"
        )

    leading = group_arr.shape[:-1]
    observed = _observed_mask(group, leading)
    if observed is None:
        observed = np.ones(leading, dtype=bool)

    methods_t = tuple(methods)
    if not methods_t:
        raise ValueError("methods must be non-empty")

    tag = cache_tag
    if tag is None and (utility_kernel != "kl" or weights is not None):
        tag = f"{utility_kernel}"

    solution_list = []
    loss_list = []
    for method in methods_t:
        result = compute_bargaining_result(
            method=method,
            baseline=baseline_arr,
            individual=individual_arr,
            group=group_arr,
            weights=weights,
            utility_kernel=utility_kernel,
            eps=eps,
            require_ir=require_ir,
            autosave=autosave,
            overwrite=overwrite,
            output_dir=output_dir,
            cache_tag=tag,
            observed=observed,
        )
        solution_list.append(result.solutions)
        loss_list.append(result.losses)

    solutions = np.stack(solution_list, axis=-1)
    losses = np.stack(loss_list, axis=-1)
    return CompromiseResult(
        solutions=solutions,
        losses=losses,
        methods=methods_t,
        observed=observed,
    )


def fit_compromise_weights(
    individual: PolicyLike,
    group: PolicyLike,
    baseline: PolicyLike,
    *,
    method: Literal["nash", "util"] = "util",
    utility_kernel: UtilityKernel = "kl",
    require_ir: bool = True,
) -> np.ndarray:
    """Fit a per-group compromise weight on the first-listed learner."""
    individual_arr = _as_probs(individual, name="individual")
    group_arr = _as_probs(group, name="group")
    baseline_arr = _as_probs(baseline, name="baseline")
    observed = _observed_mask(group, group_arr.shape[:-1])
    return optimize_weights(
        baseline=baseline_arr,
        individual=individual_arr,
        group=group_arr,
        utility_kernel=utility_kernel,
        method=method,
        require_ir=require_ir,
        observed=observed,
    )


def evaluate_compromise_fit(
    predicted: PolicyLike,
    observed: PolicyLike,
    *,
    n_trials: int,
    k: int,
    pseudocount: float = 0.5,
    n_boot: int = 10000,
    boot_chunk_size: int = 100,
    seed: Optional[int] = None,
    label: str = "",
) -> dict:
    """Aggregate Monte Carlo GOF of predicted compromise policies vs observed group policies.

    Both inputs should already be restricted to the groups being pooled
    (shape ``(n_groups, S)``).
    """
    predicted_arr = _as_probs(predicted, name="predicted")
    observed_arr = _as_probs(observed, name="observed")
    if predicted_arr.ndim != 2 or observed_arr.ndim != 2:
        raise ValueError(
            "predicted and observed must be 2-D (n_groups, S); "
            f"got {predicted_arr.shape} and {observed_arr.shape}"
        )
    return aggregate_goodness_of_fit(
        predicted_arr,
        observed_arr,
        n_trials=n_trials,
        k=k,
        pseudocount=pseudocount,
        n_boot=n_boot,
        boot_chunk_size=boot_chunk_size,
        seed=seed,
        label=label,
    )


def make_compromise_solver(
    individual: PolicyLike,
    baseline: PolicyLike,
    *,
    weights: np.ndarray | None = None,
    utility_kernel: UtilityKernel = "kl",
    eps: float = 1e-8,
) -> BargainingSolver:
    """Build a ``BargainingSolver`` for one group from policy-like inputs."""
    individual_arr = _as_probs(individual, name="individual")
    baseline_arr = _as_probs(baseline, name="baseline")
    if individual_arr.ndim == 1:
        individual_arr = individual_arr[None, :]
    return BargainingSolver(
        individual=individual_arr,
        baseline=baseline_arr,
        weights=weights,
        utility_kernel=utility_kernel,
        eps=eps,
    )


__all__ = [
    "CompromiseResult",
    "CompromiseSummary",
    "DEFAULT_METHODS",
    "compromise_policies",
    "evaluate_compromise_fit",
    "fit_compromise_weights",
    "make_compromise_solver",
    "radial_efficiency",
]
