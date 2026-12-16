"""Constrained solvers for bargaining solutions on the action simplex."""

from __future__ import annotations

import numpy as np
import cvxpy as cp
from scipy.optimize import LinearConstraint, NonlinearConstraint, minimize

from .game import BargainingGame


def policy_bounds(n_actions: int, eps: float) -> list[tuple[float, float]]:
    return [(eps, 1.0)] * n_actions


def simplex_constraint(n_actions: int) -> dict:
    return {
        "type": "eq",
        "fun": lambda x: x[:n_actions].sum() - 1.0,
        "jac": lambda x: np.concatenate([np.ones(n_actions), np.zeros(len(x) - n_actions)]),
    }


def check_result(result, name: str) -> None:
    if not result.success:
        raise RuntimeError(f"{name} optimization failed: {result.message}")


def clean_policy(policy: np.ndarray, tol: float = 1e-5) -> np.ndarray:
    deviation = abs(policy.sum() - 1.0)
    if deviation > tol:
        raise RuntimeError(f"Optimizer returned a policy outside the simplex. (sum={policy.sum():.6g}, deviation={deviation:.6g})")
    if np.min(policy) < -1e-4:
        raise RuntimeError(f"Optimizer returned substantially negative probabilities (min={np.min(policy):.6g}).")
    policy = np.maximum(policy, 0.0)
    return policy / policy.sum()


def default_guess(game: BargainingGame, interior_mix: float = 0.1) -> np.ndarray:
    mixture = game.weights @ game.individuals
    uniform = np.full(game.n_actions, 1 / game.n_actions)
    guess = (1 - interior_mix) * mixture + interior_mix * uniform
    return guess / guess.sum()


def ir_constraint(game: BargainingGame) -> dict:
    return {
        "type": "ineq",
        "fun": lambda policy: game.gains(policy) - game.eps,
        "jac": lambda policy: game.utility_jacobian(policy),
    }


def solve_smooth(
    game: BargainingGame,
    objective,
    gradient,
    *,
    require_ir: bool,
    initial_guess: np.ndarray | None = None,
    name: str,
) -> np.ndarray:
    if initial_guess is None:
        initial_guess = default_guess(game)

    constraints = [simplex_constraint(game.n_actions)]
    if require_ir:
        constraints.append(ir_constraint(game))

    result = minimize(
        fun=lambda p: -objective(p),
        jac=lambda p: -gradient(p),
        x0=initial_guess,
        method="SLSQP",
        bounds=policy_bounds(game.n_actions, max(game.eps, 1e-4)),
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 2000, "disp": False},
    )

    check_result(result, name)
    return clean_policy(result.x)


def solve_maximin(
    game: BargainingGame,
    scales: np.ndarray,
    *,
    require_ir: bool,
    name: str,
    initial_policy: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """
    max_{policy, t}  t   s.t.  gains(policy) >= t * scales

    Feasibility search = call this with scales=ones and require_ir=False.
    """
    scales = np.asarray(scales, dtype=float)
    if scales.shape != (game.n_learners,):
        raise ValueError(f"scales must have shape ({game.n_learners},).")
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError("All maximin scales must be finite and positive.")

    if initial_policy is None:
        initial_policy = default_guess(game)

    initial_ratios = game.gains(initial_policy) / scales
    if not np.all(np.isfinite(initial_ratios)):
        raise ValueError("Initial normalized gains contain NaN or infinity.")

    slack = max(1e-2, 1e-1 * max(1.0, np.max(np.abs(initial_ratios))))
    initial_t = float(np.min(initial_ratios) - slack)
    x0 = np.concatenate([initial_policy, [initial_t]])

    def objective(x):
        return -x[-1]

    def objective_jacobian(x):
        jac = np.zeros_like(x)
        jac[-1] = -1.0
        return jac

    def simplex_constraint_() -> LinearConstraint:
        x = np.concatenate([np.ones(game.n_actions), np.zeros(1)])[None, :]
        return LinearConstraint(x, 1.0, 1.0)

    def maximin_constraint(x):
        return game.gains(x[:-1]) - x[-1] * scales

    def maximin_constraint_jacobian(x):
        return np.column_stack([game.utility_jacobian(x[:-1]), -scales])

    constraints = [
        simplex_constraint_(),
        NonlinearConstraint(maximin_constraint, 0, np.inf, jac=maximin_constraint_jacobian),
    ]

    result = minimize(
        fun=objective,
        jac=objective_jacobian,
        x0=x0,
        method="SLSQP",
        bounds=[*policy_bounds(game.n_actions, max(game.eps, 1e-4)), (None, None)],
        constraints=constraints,
        options={"ftol": 1e-10, "maxiter": 2000, "disp": False},
    )

    constraint_ok = np.min(maximin_constraint(result.x)) >= -1e-6

    if not result.success and not constraint_ok:
        raise RuntimeError(
            f"{name} optimization failed: {result.message}\n"
            f"Initial gains: {game.gains(initial_policy)}\n"
            f"Initial t: {initial_t}\n"
            f"Initial constraint minimum: {np.min(maximin_constraint(x0))}\n"
            f"Final constraint minimum: {np.min(maximin_constraint(result.x))}"
        )

    policy = clean_policy(result.x[:-1], tol=1e-3)
    optimal_t = float(result.x[-1])

    if require_ir and np.min(game.gains(policy)) < game.eps:
        raise ValueError(
            f"{name} optimum is not strictly individually rational. "
            f"Minimum gain={np.min(game.gains(policy)):.6g}, optimal t={optimal_t:.6g}."
        )

    return policy, optimal_t


def solve_maximin_cvxpy(
    game: BargainingGame,
    scales: np.ndarray,
    *,
    require_ir: bool,
    name: str,
) -> tuple[np.ndarray, float]:
    n = game.n_actions
    policy = cp.Variable(n)
    t = cp.Variable()

    # gains_i(policy) = -sum_a individuals[i,a] * (log(individuals[i,a]) - log(policy[a])) - baseline_utilities[i]
    kl_terms = cp.sum(
        cp.multiply(game.individuals, cp.log(game.individuals) - cp.log(cp.reshape(policy, (1, n), order='C'))),
        axis=1,
    )
    gains_expr = -kl_terms - game.baseline_utilities  # concave in policy

    constraints = [
        cp.sum(policy) == 1,
        policy >= max(game.eps, 1e-6),
        gains_expr - t * scales >= 0,
    ]
    if require_ir:
        constraints.append(gains_expr >= game.eps)

    prob = cp.Problem(cp.Maximize(t), constraints)
    prob.solve(solver=cp.SCS, eps=1e-8)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(f"{name} (cvxpy) failed: status={prob.status}")

    return clean_policy(np.asarray(policy.value)), float(t.value)
