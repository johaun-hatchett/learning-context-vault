"""The four canonical bargaining solution concepts, computed on the utilitarian Pareto frontier.

Every mixture `frontier_coords` of the learners' marginal policies (weights on the simplex
that sum to one) traces out a point on the frontier via `frontier_policy`; each solution
concept just picks out a different point. This relies on every utility method in
`UTILITY_KERNELS` being concave in the policy (verified for all five): for concave utilities,
the Pareto frontier of the attainable utility set coincides exactly with the set of
weighted-utilitarian maximizers as `frontier_coords` ranges over the simplex -- a standard
supporting-hyperplane result, not a KL-specific one. What *is* method-specific is only the
fastest way to compute that maximizer for given `frontier_coords`: kl/reverse_kl/h2 have closed
forms; jeffreys/js don't and fall back to a numerical sub-solve.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar, root

from .game import BargainingGame
from .simplex import solve_smooth

# ------------------------------------------------------------------
# Frontier primitives
# ------------------------------------------------------------------


def frontier_policy(game: BargainingGame, frontier_coords: np.ndarray) -> np.ndarray:
    """The weighted-utilitarian-optimal policy for these implicit weights:
    argmax_pi frontier_coords @ game.utilities(pi), s.t. pi on the simplex.

    kl/reverse_kl/h2 have closed-form solutions to this (see `lcv/policy/divergences/`'s
    per-method docstrings for the derivations). jeffreys/js have no closed form -- their
    weighted-utilitarian stationarity condition is transcendental -- so they fall back to a
    numerical sub-solve, seeded from the (generally suboptimal, but always-valid and smoothly
    varying with frontier_coords) arithmetic mixture as a starting guess.
    """
    if game.utility_kernel == "kl":
        return frontier_coords @ game.individuals

    if game.utility_kernel == "reverse_kl":
        log_geometric_mean = frontier_coords @ np.log(game.individuals)
        weights = np.exp(log_geometric_mean - log_geometric_mean.max())  # avoid overflow; softmax is shift-invariant
        return weights / weights.sum()

    if game.utility_kernel == "h2":
        sqrt_mixture = frontier_coords @ np.sqrt(game.individuals)
        weights = sqrt_mixture ** 2
        return weights / weights.sum()

    initial_guess = frontier_coords @ game.individuals
    initial_guess = np.clip(initial_guess, 1e-6, None)
    initial_guess /= initial_guess.sum()
    return solve_smooth(
        game,
        objective=lambda p: frontier_coords @ game.utilities(p),
        gradient=lambda p: frontier_coords @ game.utility_jacobian(p),
        require_ir=False,
        initial_guess=initial_guess,
        name=f"frontier_policy ({game.utility_kernel})",
    )


def frontier_gains(game: BargainingGame, frontier_coords: np.ndarray) -> np.ndarray:
    return game.gains(frontier_policy(game, frontier_coords))


# ------------------------------------------------------------------
# Shared solvers
# ------------------------------------------------------------------


# jeffreys/js route frontier_policy through a nested SLSQP solve rather than a closed form, which
# isn't reproducible to better than ~1e-6 in the resulting gains at fine x resolutions (each call
# is an independent optimization, not a smooth analytic function). Demanding tighter convergence
# than that from the outer root-find/Nelder-Mead search is asking them to chase noise -- they'll
# never detect convergence and burn through their iteration budget. Loosen their tolerances only
# for these two methods; kl/reverse_kl/h2 stay at their original tight, closed-form-appropriate values.
_NESTED_SOLVE_KERNELS = {"jeffreys", "js"}


def _solve_frontier_equations(game: BargainingGame, equations_fn, *, name: str) -> np.ndarray:
    """
    equations_fn: callable(frontier_coords) -> array of (n_learners - 1) residuals to zero out.
    Used for egalitarian (equal gains) and KS (equal gain ratios).
    """
    n = game.n_learners

    def wrapped(x):
        frontier_coords = np.concatenate([x, [1.0 - x.sum()]])
        # root()'s hybr search explores x outside the valid simplex (e.g. negative weights) during
        # its search, even though the converged root is checked for validity below. A negative
        # weight makes frontier_policy's weighted objective a difference of concave terms rather
        # than a sum -- not concave, so kl/reverse_kl/h2's closed forms are applied outside their
        # derivation's validity, and jeffreys/js's nested solve loses its unique-optimum guarantee
        # and can fail outright. Clip before ever calling equations_fn, same as
        # _optimize_frontier_objective already does for its own search.
        clipped = np.clip(frontier_coords, 0, 1)
        total = clipped.sum()
        if total > 0:
            clipped = clipped / total
        return equations_fn(clipped)

    tol = 1e-6 if game.utility_kernel in _NESTED_SOLVE_KERNELS else None
    result = root(wrapped, np.full(n - 1, 1.0 / n), method="hybr", tol=tol)
    frontier_coords = np.concatenate([result.x, [1.0 - result.x.sum()]])

    interior_valid = result.success and np.all(frontier_coords >= -1e-9) and np.all(frontier_coords <= 1 + 1e-9)
    if not interior_valid:
        return None  # caller falls back to constrained search

    frontier_coords = np.clip(frontier_coords, 0, 1)
    return frontier_coords / frontier_coords.sum()


def _optimize_frontier_objective(game: BargainingGame, objective_fn, *, name: str) -> np.ndarray:
    """
    objective_fn: callable(frontier_coords) -> float to MAXIMIZE.
    Used for Nash, and as the constrained fallback for egalitarian/KS corner solutions.
    """
    n = game.n_learners

    def free_objective(free_coords):
        frontier_coords = np.concatenate([free_coords, [1.0 - free_coords.sum()]])
        if np.any(frontier_coords < -1e-9) or np.any(frontier_coords > 1 + 1e-9):
            return -1e20
        return objective_fn(np.clip(frontier_coords, 0, 1))

    if game.utility_kernel in _NESTED_SOLVE_KERNELS:
        # 1e-6 sits right at the nested solve's own noise floor -- borderline enough to
        # occasionally miss convergence within maxiter. Give it more margin on both fronts.
        tolerances = {"xatol": 1e-5, "fatol": 1e-5, "maxiter": 4000}
    else:
        tolerances = {"xatol": 1e-9, "fatol": 1e-12, "maxiter": 2000}

    result = minimize(
        lambda x: -free_objective(x),
        np.full(n - 1, 1.0 / n),
        method="Nelder-Mead",
        options=tolerances,
    )
    if not result.success:
        raise RuntimeError(f"{name} frontier optimization failed: {result.message}")

    frontier_coords = np.clip(np.concatenate([result.x, [1.0 - result.x.sum()]]), 0, 1)
    return frontier_coords / frontier_coords.sum()


# ------------------------------------------------------------------
# The four solution concepts
# ------------------------------------------------------------------


def utilitarian(game: BargainingGame, *, require_ir: bool = True) -> np.ndarray:
    policy = frontier_policy(game, game.weights)
    if not require_ir or np.all(game.gains(policy) >= game.eps):
        return policy

    frontier_coords = _optimize_frontier_objective(
        game,
        objective_fn=lambda x: float(game.weights @ frontier_gains(game, x)),
        name="Utilitarian",
    )
    return frontier_policy(game, frontier_coords)


def egalitarian(game: BargainingGame, *, require_ir: bool = True) -> np.ndarray:
    if game.n_learners == 1:
        return game.individuals[0].copy()

    frontier_coords = _solve_frontier_equations(
        game,
        equations_fn=lambda x: frontier_gains(game, x)[:-1] - frontier_gains(game, x)[-1],
        name="Egalitarian",
    )
    if frontier_coords is None:
        frontier_coords = _optimize_frontier_objective(
            game,
            objective_fn=lambda x: float(np.min(frontier_gains(game, x))),
            name="Egalitarian",
        )

    policy = frontier_policy(game, frontier_coords)
    if require_ir and np.min(game.gains(policy)) < game.eps:
        raise ValueError(f"Egalitarian optimum is not strictly IR. Min gain={np.min(game.gains(policy)):.6g}.")
    return policy


def kalai_smorodinsky(game: BargainingGame, *, require_ir: bool = True) -> np.ndarray:
    if np.any(game.utopia_gains <= 0):
        raise ValueError("Kalai-Smorodinsky requires every learner to have a strictly positive utopia gain.")
    if game.n_learners == 1:
        return game.individuals[0].copy()

    def ratios(frontier_coords):
        return frontier_gains(game, frontier_coords) / game.utopia_gains

    frontier_coords = _solve_frontier_equations(
        game,
        equations_fn=lambda x: ratios(x)[:-1] - ratios(x)[-1],
        name="Kalai-Smorodinsky",
    )
    if frontier_coords is None:
        frontier_coords = _optimize_frontier_objective(
            game,
            objective_fn=lambda x: float(np.min(ratios(x))),
            name="Kalai-Smorodinsky",
        )

    policy = frontier_policy(game, frontier_coords)
    if require_ir and np.min(game.gains(policy)) < game.eps:
        raise ValueError(f"KS optimum is not strictly IR. Min gain={np.min(game.gains(policy)):.6g}.")
    return policy


def nash(game: BargainingGame) -> np.ndarray:
    if game.n_learners == 1:
        return game.individuals[0].copy()

    if game.n_learners == 2 and game.utility_kernel == "kl":
        # Along the arithmetic frontier, g_0 is increasing and g_1 decreasing.
        # Their zeroes bracket the entire IR interval. Searching that interval
        # avoids the flat infeasibility penalty that can trap Nelder-Mead when
        # its starting simplex lies outside the positive-gain region.
        def gains(w):
            return frontier_gains(game, np.array([w, 1.0 - w]))

        left, right = gains(0.0), gains(1.0)
        if right[0] <= 0 or left[1] <= 0:
            raise ValueError("Nash requires a policy with positive gains for both learners.")
        lo = 0.0 if left[0] > 0 else brentq(lambda w: gains(w)[0], 0.0, 1.0, xtol=1e-14)
        hi = 1.0 if right[1] > 0 else brentq(lambda w: gains(w)[1], 0.0, 1.0, xtol=1e-14)
        if lo >= hi:
            raise ValueError("Nash has no positive-gain frontier interval.")

        def loss(w):
            g = gains(w)
            return -float(game.weights @ np.log(g)) if np.all(g > 0) else np.inf

        result = minimize_scalar(loss, bounds=(lo, hi), method="bounded",
                                 options={"xatol": 1e-12, "maxiter": 1000})
        if not result.success:
            raise RuntimeError(f"Nash interval optimization failed: {result.message}")
        # Include feasible endpoints (possible with unequal/zero objective weights).
        w = min([lo, float(result.x), hi], key=loss)
        policy = frontier_policy(game, np.array([w, 1.0 - w]))
        if not np.isfinite(loss(w)) or np.any(game.gains(policy) <= 0):
            raise ValueError("Nash optimization did not produce positive gains for both learners.")
        return policy

    def objective(x):
        g = frontier_gains(game, x)
        if np.any(g <= 0):
            return -1e20
        return float(game.weights @ np.log(g))

    frontier_coords = _optimize_frontier_objective(game, objective, name="Nash")
    policy = frontier_policy(game, frontier_coords)
    if np.any(game.gains(policy) <= 0):
        raise ValueError("Nash optimization did not produce strictly positive gains.")
    return policy


def curb_cut(game: BargainingGame, *, require_ir: bool = True) -> np.ndarray:
    """Design for the marginal learner; broadcast to the group."""
    if game.n_learners == 1:
        return game.individuals[0].copy()

    margin = int(np.argmax(game.utopia_gains))
    corner = np.eye(game.n_learners)[margin]
    policy = frontier_policy(game, corner)

    if not require_ir or np.all(game.gains(policy) >= game.eps):
        return policy

    if game.n_learners == 2:
        other = 1 - margin

        def coords(lam):
            x = np.empty(2)
            x[margin], x[other] = lam, 1. - lam
            return x

        lam = brentq(lambda l: frontier_gains(game, coords(l))[other] - game.eps, 0, 1, xtol=1e-12)
        return frontier_policy(game, coords(lam))

    others = np.arange(game.n_learners) != margin

    def objective(x):
        g = frontier_gains(game, x)
        return float(g[margin]) if np.all(g[others] >= game.eps) else -1e20

    frontier_coords = _optimize_frontier_objective(game, objective, name="Curb-Cut")
    return frontier_policy(game, frontier_coords)
