"""The instructional social-choice game: learners disagree over a shared instructional policy."""

from __future__ import annotations

import dataclasses
from typing import Callable, Literal, Mapping, NamedTuple

import numpy as np

from ...divergences import (
    kl_divergence, kl_divergence_gradient,
    reverse_kl_divergence, reverse_kl_divergence_gradient,
    jeffreys_divergence, jeffreys_divergence_gradient,
    js_divergence, js_divergence_gradient,
    hellinger_squared_distance, hellinger_squared_distance_gradient,
)

# "tvd" deliberately excluded: total variation distance is piecewise-linear, so it has no smooth
# stationarity condition for frontier.py's frontier_policy to exploit (closed-form or otherwise),
# and nesting a non-smooth sub-solve inside root-finding would be numerically fragile.
UtilityKernel = Literal["kl", "reverse_kl", "jeffreys", "js", "h2"]


class DivergenceKernel(NamedTuple):
    """A divergence and its gradient (w.r.t. the second argument)."""
    divergence: Callable[..., np.ndarray]
    gradient: Callable[..., np.ndarray]


UTILITY_KERNELS: Mapping[UtilityKernel, DivergenceKernel] = {
    "kl": DivergenceKernel(kl_divergence, kl_divergence_gradient),
    "reverse_kl": DivergenceKernel(reverse_kl_divergence, reverse_kl_divergence_gradient),
    "jeffreys": DivergenceKernel(jeffreys_divergence, jeffreys_divergence_gradient),
    "js": DivergenceKernel(js_divergence, js_divergence_gradient),
    "h2": DivergenceKernel(hellinger_squared_distance, hellinger_squared_distance_gradient),
}


def _validate_policy(policy: np.ndarray, name: str) -> None:
    if np.any(policy < 0):
        raise ValueError(f"{name} contains negative probabilities.")
    if not np.isclose(policy.sum(), 1.0, atol=1e-8):
        raise ValueError(f"{name} must sum to one.")


def _validate_policy_matrix(policies: np.ndarray, name: str) -> None:
    if np.any(policies < 0):
        raise ValueError(f"{name} contains negative probabilities.")
    row_sums = policies.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-8):
        raise ValueError(f"Each row of {name} must sum to one.")


@dataclasses.dataclass(frozen=True)
class BargainingGame:
    individuals: np.ndarray        # (n_learners, n_actions)
    baseline: np.ndarray           # (n_actions,)
    weights: np.ndarray            # (n_learners,)
    utility_kernel: UtilityKernel
    eps: float = 1e-8

    @property
    def n_learners(self) -> int:
        return self.individuals.shape[0]

    @property
    def n_actions(self) -> int:
        return self.individuals.shape[1]

    @property
    def baseline_utilities(self) -> np.ndarray:
        return self.utilities(self.baseline)

    @property
    def utopia_gains(self) -> np.ndarray:
        # max_pi -D(pi_i || pi) == 0 (when pi == pi_i)
        return -self.baseline_utilities

    def __post_init__(self):
        _validate_policy_matrix(self.individuals, "individual")
        _validate_policy(self.baseline, "baseline")
        if self.baseline.shape != (self.n_actions,):
            raise ValueError(f"baseline must have shape ({self.n_actions},).")
        if self.weights.shape != (self.n_learners,):
            raise ValueError(f"weights must have shape ({self.n_learners},).")
        if np.any(self.weights < 0) or self.weights.sum() <= 0:
            raise ValueError("weights must be nonnegative and not all zero.")

    @property
    def _kernel(self) -> DivergenceKernel:
        return UTILITY_KERNELS[self.utility_kernel]

    def utilities(self, policy: np.ndarray) -> np.ndarray:
        """u_i(policy) = -D(pi_i || policy), shape (n_learners,)."""
        return -self._kernel.divergence(self.individuals, policy, axis=-1)

    def gains(self, policy: np.ndarray) -> np.ndarray:
        """g_i(policy) = u_i(policy) - u_i(pi0)."""
        return self.utilities(policy) - self.baseline_utilities

    def normalized_gains(self, policy: np.ndarray) -> np.ndarray:
        """g_i(policy) / g*_i(policy)."""
        return self.gains(policy) / self.utopia_gains

    def utility_jacobian(self, policy: np.ndarray) -> np.ndarray:
        """d u_i / d policy[a] = d(-D)/dq = -d(D)/dq. Shape (n_learners, n_actions)."""
        return -self._kernel.gradient(self.individuals, policy)


def make_game(
    individual: np.ndarray,
    baseline: np.ndarray,
    weights: np.ndarray | None = None,
    utility_kernel: UtilityKernel = "kl",
    eps: float = 1e-8,
) -> BargainingGame:
    if individual.ndim != 2:
        raise ValueError("individual must have shape (n_learners, n_actions).")

    n_learners = individual.shape[0]

    if weights is None:
        weights = np.full(n_learners, 1.0 / n_learners)
    else:
        weights = np.asarray(weights, dtype=float)
        weights = weights / weights.sum()

    return BargainingGame(
        individuals=individual,
        baseline=baseline,
        weights=weights,
        utility_kernel=utility_kernel,
        eps=eps,
    )
