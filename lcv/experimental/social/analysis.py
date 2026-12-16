"""Post-hoc analysis of solved compromise results: distinct-group masking, per-method summary stats, and per-group weight fitting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from tqdm.auto import trange

from .game import UtilityKernel, UTILITY_KERNELS
from .solver import BargainingSolver
from ...divergences import kl_divergence, normalize
from ...stats import ConfidenceInterval, EdgeSpec, JackknifeEstimate, jackknife_mean


def get_distinct_mask(array: np.ndarray, drop_last_dim: bool = False) -> np.ndarray:
    """Mask out groups where the same context was drawn more than once (e.g. the diagonal)."""
    leading_shape = array.shape[:-1] if drop_last_dim else array.shape
    mask = np.ones(leading_shape, dtype=bool)

    n_groups = np.prod(leading_shape)

    for flat_idx in range(n_groups):
        array_idx = np.unravel_index(flat_idx, leading_shape)
        if len(set(array_idx)) != len(array_idx):
            mask[array_idx] = False
    return mask


@dataclass
class CompromiseSummary:
    """Jackknife summary of per-method losses and win rates over a pair matrix.

    Each of ``loss``, ``overall_win``, and ``pairwise_win`` is a DataFrame with
    columns ``estimate``, ``se``, and ``ci`` (a ``(low, high)``
    ``ConfidenceInterval``). ``loss`` / ``overall_win`` are indexed by method;
    ``pairwise_win`` uses a ``(method, opponent)`` MultiIndex.
    """

    loss: pd.DataFrame
    overall_win: pd.DataFrame
    pairwise_win: pd.DataFrame


_ESTIMATE_COLUMNS = ("estimate", "se", "ci")


def _estimate_row(est: JackknifeEstimate, *, alpha: float) -> dict[str, object]:
    ci = est.confidence_interval(alpha=alpha)
    return {
        "estimate": float(est.estimate),
        "se": float(est.se),
        "ci": ConfidenceInterval(low=float(ci.low), high=float(ci.high)),
    }


def _empty_estimate_frame(
    *, index: pd.Index | list[str] | None = None, index_names: list[str] | None = None
) -> pd.DataFrame:
    if index is None:
        frame = pd.DataFrame(columns=list(_ESTIMATE_COLUMNS))
        if index_names is not None:
            frame.index = pd.MultiIndex.from_tuples([], names=index_names)
        return frame
    return pd.DataFrame(
        {
            "estimate": np.nan,
            "se": np.nan,
            "ci": pd.Series([(np.nan, np.nan)] * len(index), index=index, dtype=object),
        },
        index=index,
    )


def _finite_comparison_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.isfinite(a) & np.isfinite(b)


def compute_summary(
    losses: np.ndarray,
    methods: Sequence[str],
    *,
    edges: EdgeSpec,
    alpha: float = 0.05,
) -> CompromiseSummary:
    """Jackknife mean loss, overall win rate, and pairwise win rates.

    Parameters
    ----------
    losses
        Square pair-indexed losses with trailing method axis, shape ``(n, n, M)``.
    methods
        Length-``M`` method labels (row index of the returned tables).
    edges
        Which pair cells to include (same ``EdgeSpec`` as ``jackknife_mean``).
    alpha
        Two-sided CI level passed to ``JackknifeEstimate.confidence_interval``.
    """
    losses = np.asarray(losses, dtype=float)
    methods = list(methods)
    if losses.ndim != 3 or losses.shape[0] != losses.shape[1]:
        raise ValueError(
            f"losses must have shape (n, n, n_methods), got {losses.shape}"
        )
    n, _, n_methods = losses.shape
    if len(methods) != n_methods:
        raise ValueError(
            f"len(methods)={len(methods)} does not match losses.shape[-1]={n_methods}"
        )

    if not methods:
        empty = _empty_estimate_frame()
        return CompromiseSummary(
            loss=empty.copy(),
            overall_win=empty.copy(),
            pairwise_win=_empty_estimate_frame(index_names=["method", "opponent"]),
        )

    finite_all = np.all(np.isfinite(losses), axis=-1)
    winners = np.full((n, n), -1, dtype=int)
    if np.any(finite_all):
        winners[finite_all] = np.argmin(losses[finite_all], axis=-1)

    loss_rows: list[dict[str, object]] = []
    overall_rows: list[dict[str, object]] = []
    pairwise_rows: list[dict[str, object]] = []

    for i, method in enumerate(methods):
        loss_est = jackknife_mean(losses[..., i], edges=edges)
        loss_rows.append({"method": method, **_estimate_row(loss_est, alpha=alpha)})

        overall = np.where(finite_all, (winners == i).astype(float), np.nan)
        win_est = jackknife_mean(overall, edges=edges)
        overall_rows.append({"method": method, **_estimate_row(win_est, alpha=alpha)})

        for j, opponent in enumerate(methods):
            if i == j:
                continue
            li, lj = losses[..., i], losses[..., j]
            comparable = _finite_comparison_mask(li, lj)
            beat = np.where(comparable, (li < lj).astype(float), np.nan)
            pair_est = jackknife_mean(beat, edges=edges)
            pairwise_rows.append(
                {
                    "method": method,
                    "opponent": opponent,
                    **_estimate_row(pair_est, alpha=alpha),
                }
            )

    loss = pd.DataFrame(loss_rows).set_index("method")
    overall_win = pd.DataFrame(overall_rows).set_index("method")
    pairwise_win = pd.DataFrame(pairwise_rows).set_index(["method", "opponent"])
    return CompromiseSummary(loss=loss, overall_win=overall_win, pairwise_win=pairwise_win)


def _pearson_chi2_statistic(
    counts: np.ndarray, expected_policy: np.ndarray, *, axis: int = -1
) -> np.ndarray:
    """Pearson chi-square statistic against a hypothesized policy."""
    n = counts.sum(axis=axis, keepdims=True)
    expected = np.clip(expected_policy * n, 1e-12, None)
    return np.sum((counts - expected) ** 2 / expected, axis=axis)


def _weighted_sample_without_replacement(
    weights: np.ndarray, k: int, size: int, rng: np.random.Generator
) -> np.ndarray:
    """Vectorized Efraimidis-Spirakis sampling of k distinct categories without replacement.

    ``weights`` are sampling weights, not target frequencies: with ``weights = policy``
    the chance of picking each category is flatter than ``k * policy``. Pass
    :func:`calibrated_sampling_weights` to reproduce a policy.
    """
    n_actions = weights.shape[-1]
    u = rng.random((size, n_actions))
    # log of the usual key u ** (1 / w): same order, but no underflow to 0 for tiny weights
    with np.errstate(divide="ignore"):
        keys = np.log(u) / weights
    top_k = np.argpartition(keys, -k, axis=1)[:, -k:]
    indicator = np.zeros((size, n_actions), dtype=np.int64)
    np.put_along_axis(indicator, top_k, 1, axis=1)
    return indicator


_RACE_TIMES = np.geomspace(1e-6, 1e7, 400)
_ROW_CHUNK = 64


def inclusion_probabilities(weights: np.ndarray, k: int) -> np.ndarray:
    """Exact chance that Efraimidis-Spirakis sampling of ``k`` categories includes each one.

    The sampler is an exponential race: category ``a`` arrives at an Exp(``w_a``) time and
    the first ``k`` arrivals are picked, so
    ``P(a picked) = int_0^inf w_a exp(-w_a t) P(fewer than k others arrived by t) dt``.
    The count of other arrivals is Poisson-binomial; it is built from prefix and suffix
    recursions truncated at ``k``, and the integral is taken on a log-spaced time grid.
    ``weights``: ``(..., n_actions)``, normalized internally. Rows sum to ``k``.
    """
    w = np.asarray(weights, dtype=float)
    lead, n = w.shape[:-1], w.shape[-1]
    w = (w / w.sum(axis=-1, keepdims=True)).reshape(-1, n)
    probs = np.concatenate(
        [_race_inclusion(w[i : i + _ROW_CHUNK], k) for i in range(0, len(w), _ROW_CHUNK)]
    )
    return probs.reshape(lead + (n,))


def _race_inclusion(w: np.ndarray, k: int) -> np.ndarray:
    n = w.shape[-1]
    t = _RACE_TIMES
    arrived = -np.expm1(-w[:, None, :] * t[None, :, None])  # (R, T, n)

    def counts_before(order):
        out = np.empty(arrived.shape + (k,))
        dist = np.zeros(arrived.shape[:2] + (k,))
        dist[..., 0] = 1.0
        for a in order:
            out[:, :, a] = dist
            p = arrived[:, :, a, None]
            shifted = np.concatenate([np.zeros_like(dist[..., :1]), dist[..., :-1]], axis=-1)
            dist = dist * (1 - p) + shifted * p
        return out

    before = counts_before(range(n))
    after = counts_before(range(n - 1, -1, -1))
    # P(at most k-1 others arrived) = sum_{i+j<=k-1} before[i] * after[j]
    cum_after = np.cumsum(after, axis=-1)
    fewer = np.einsum("rtai,rtai->rta", before, cum_after[..., ::-1])
    density = w[:, None, :] * np.exp(-w[:, None, :] * t[None, :, None]) * fewer
    return np.trapezoid(density * t[None, :, None], np.log(t), axis=1)


def calibrated_sampling_weights(
    policy: np.ndarray, k: int, *, tol: float = 1e-4, max_iter: int = 300
) -> np.ndarray:
    """Sampling weights whose Efraimidis-Spirakis draws pick each category with chance ``k * policy``.

    Simulated trials then reproduce ``policy`` on average, so the empirical policy of
    ``n`` simulated trials converges to ``policy`` rather than to a flatter one. A target
    above ``1/k`` cannot be met (a category appears at most once per trial); such
    categories are always picked and the rest are rescaled to fill the remaining slots.
    """
    pi = np.asarray(policy, dtype=float)
    lead, n = pi.shape[:-1], pi.shape[-1]
    pi = (pi / pi.sum(axis=-1, keepdims=True)).reshape(-1, n)

    target = k * pi
    always = np.zeros_like(target, dtype=bool)
    for _ in range(n):
        over = (target > 1) & ~always
        if not over.any():
            break
        always |= over
        free = k - always.sum(axis=-1, keepdims=True)
        rest = np.where(always, 0.0, target)
        target = np.where(always, 1.0, rest * free / rest.sum(axis=-1, keepdims=True))

    w = pi.copy()
    for _ in range(max_iter):
        w = np.where(always, 0.0, w)
        w = np.where(always, 1e4 * w.max(axis=-1, keepdims=True), w)
        w /= w.sum(axis=-1, keepdims=True)
        got = inclusion_probabilities(w, k)
        err = np.where(always, 0.0, np.abs(got - target)).max()
        if err < tol:
            break
        w = np.where(always, w, w * target / got)
    return w.reshape(lead + (n,))


def monte_carlo_goodness_of_fit(
    observed_policy: np.ndarray,
    predicted_policy: np.ndarray,
    *,
    n_trials: int,
    k: int,
    pseudocount: float = 0.5,
    n_boot: int = 2000,
    seed: Optional[int] = None,
) -> dict:
    """Monte Carlo goodness-of-fit test for one group.

    Simulated trials use :func:`calibrated_sampling_weights`, so under the null their
    expected policy is ``predicted_policy``.
    """
    n_total = n_trials * k

    observed_kl = kl_divergence(observed_policy, predicted_policy)
    observed_chi2 = _pearson_chi2_statistic(observed_policy * n_total, predicted_policy)

    rng = np.random.default_rng(seed)
    trial_draws = _weighted_sample_without_replacement(
        calibrated_sampling_weights(predicted_policy, k), k, n_boot * n_trials, rng
    )
    sim_counts = trial_draws.reshape(n_boot, n_trials, -1).sum(axis=1)
    sim_policy = normalize(sim_counts, pseudocount=pseudocount, axis=-1)

    sim_kl = kl_divergence(sim_policy, predicted_policy, axis=-1)
    sim_chi2 = _pearson_chi2_statistic(sim_policy * n_total, predicted_policy, axis=-1)

    kl_pvalue = (1 + np.sum(sim_kl >= observed_kl)) / (n_boot + 1)
    chi2_pvalue = (1 + np.sum(sim_chi2 >= observed_chi2)) / (n_boot + 1)

    return {
        "kl_stat": float(observed_kl),
        "kl_pvalue": float(kl_pvalue),
        "chi2_stat": float(observed_chi2),
        "chi2_pvalue": float(chi2_pvalue),
    }


def batch_goodness_of_fit(
    predicted_solutions: np.ndarray,
    observed_policy: np.ndarray,
    *,
    n_trials: int,
    k: int,
    pseudocount: float = 0.5,
    n_boot: int = 2000,
    seed: Optional[int] = None,
    label: str = "",
) -> dict:
    """Run ``monte_carlo_goodness_of_fit`` for every group."""
    leading_shape = observed_policy.shape[:-1]
    n_groups = math.prod(leading_shape)

    kl_pvalues = np.empty(leading_shape)
    chi2_pvalues = np.empty(leading_shape)

    for flat_idx in trange(n_groups, desc=f"GOF ({label})" if label else "GOF"):
        array_idx = np.unravel_index(flat_idx, leading_shape)

        result = monte_carlo_goodness_of_fit(
            observed_policy[array_idx],
            predicted_solutions[array_idx],
            n_trials=n_trials,
            k=k,
            pseudocount=pseudocount,
            n_boot=n_boot,
            seed=None if seed is None else seed + flat_idx,
        )
        kl_pvalues[array_idx] = result["kl_pvalue"]
        chi2_pvalues[array_idx] = result["chi2_pvalue"]

    return {"kl_pvalues": kl_pvalues, "chi2_pvalues": chi2_pvalues}


def aggregate_goodness_of_fit(
    predicted_solutions: np.ndarray,
    observed_policy: np.ndarray,
    *,
    n_trials: int,
    k: int,
    pseudocount: float = 0.5,
    n_boot: int = 10000,
    boot_chunk_size: int = 100,
    seed: Optional[int] = None,
    label: str = "",
) -> dict:
    """Pool the theory-as-generator GOF test across every group into one confirmatory test.

    Simulated trials use :func:`calibrated_sampling_weights`, so under the null their
    expected policy is each group's prediction.

    ``predicted_solutions`` / ``observed_policy``: ``(n_groups, n_actions)``, already
    restricted to whichever groups should be pooled.
    """
    predicted_solutions = np.asarray(predicted_solutions, dtype=float)
    observed_policy = np.asarray(observed_policy, dtype=float)
    n_groups, n_actions = predicted_solutions.shape
    n_total = n_trials * k

    observed_kl = float(kl_divergence(observed_policy, predicted_solutions, axis=-1).sum())
    observed_chi2 = float(
        _pearson_chi2_statistic(
            observed_policy * n_total, predicted_solutions, axis=-1
        ).sum()
    )

    tiled_weights = np.repeat(calibrated_sampling_weights(predicted_solutions, k), n_trials, axis=0)

    rng = np.random.default_rng(seed)
    kl_ge = 0
    chi2_ge = 0
    for start in trange(
        0,
        n_boot,
        boot_chunk_size,
        desc=f"Aggregate GOF ({label})" if label else "Aggregate GOF",
    ):
        chunk = min(boot_chunk_size, n_boot - start)
        chunk_weights = np.tile(tiled_weights, (chunk, 1))
        trial_draws = _weighted_sample_without_replacement(
            chunk_weights, k, chunk_weights.shape[0], rng
        )
        sim_counts = trial_draws.reshape(chunk, n_groups, n_trials, n_actions).sum(axis=2)
        sim_policy = normalize(sim_counts, pseudocount=pseudocount, axis=-1)

        sim_kl_agg = kl_divergence(sim_policy, predicted_solutions[None], axis=-1).sum(
            axis=1
        )
        sim_chi2_agg = _pearson_chi2_statistic(
            sim_policy * n_total, predicted_solutions[None], axis=-1
        ).sum(axis=1)

        kl_ge += int(np.sum(sim_kl_agg >= observed_kl))
        chi2_ge += int(np.sum(sim_chi2_agg >= observed_chi2))

    return {
        "kl_stat": observed_kl,
        "kl_pvalue": (1 + kl_ge) / (n_boot + 1),
        "chi2_stat": observed_chi2,
        "chi2_pvalue": (1 + chi2_ge) / (n_boot + 1),
        "n_groups": n_groups,
    }


def fit_pair_weight(
    mask: list[int],
    baseline: np.ndarray,
    individual: np.ndarray,
    group: np.ndarray,
    utility_kernel: UtilityKernel,
    method: Literal["nash", "util"],
    require_ir: bool = True,
):
    """Find the weight on learner ``mask[0]`` that best explains an observed pair policy."""

    def loss(w, *, solver: BargainingSolver):
        weights = np.array([w, 1.0 - w])
        solver.set_weights(weights)
        pred = solver.solve(method=method, require_ir=require_ir)
        obs = group[*mask]
        divergence = UTILITY_KERNELS[utility_kernel].divergence
        return divergence(obs, pred)

    solver = BargainingSolver(
        individual=individual[mask],
        baseline=baseline,
        eps=1e-8,
    )

    result = minimize_scalar(
        lambda w: loss(w, solver=solver),
        bounds=(0.0, 1.0),
        method="bounded",
    )

    if not result.success:
        raise RuntimeError(result.message)

    solver.set_weights(np.array([result.x, 1.0 - result.x]))
    solution = solver.solve(method=method, require_ir=require_ir)

    return {
        "weight1": result.x,
        "solution": solution,
        "loss": loss(result.x, solver=solver),
    }


def optimize_weights(
    baseline: np.ndarray,
    individual: np.ndarray,
    group: np.ndarray,
    *,
    utility_kernel: UtilityKernel,
    method: Literal["nash", "util"],
    require_ir: bool = True,
    observed: Optional[np.ndarray] = None,
):
    """Fit a compromise weight for every pair of contexts in ``group``."""
    leading_shape = group.shape[:-1]
    weights = np.full(leading_shape, np.nan, dtype=float)

    if observed is None:
        observed = np.ones(leading_shape, dtype=bool)
    else:
        observed = np.asarray(observed, dtype=bool)

    n_groups = math.prod(leading_shape)

    for flat_idx in trange(n_groups):
        array_idx = np.unravel_index(flat_idx, leading_shape)
        if not observed[array_idx]:
            continue

        weights[*array_idx] = fit_pair_weight(
            mask=list(array_idx),
            baseline=baseline,
            individual=individual,
            group=group,
            utility_kernel=utility_kernel,
            method=method,
            require_ir=require_ir,
        )["weight1"]

    return weights
