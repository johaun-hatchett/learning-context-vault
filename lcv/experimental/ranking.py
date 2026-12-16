"""Plackett-Luce ranking model: how we turn a tutor's rankings into preferences over all 22 strategies.

An observed ranking is a list of tiers, best first, e.g. [[3], [7, 1], [5]]: strategy 3 first, then 7 and 1 tied, then 5.

The model is Plackett-Luce: from the strategies not yet placed, the next one is chosen with probability proportional to
exp(strategy_scores[strategy]). Strategy scores are higher = ranked earlier, defined up to a constant (we center them).

Ties. Plackett-Luce has no tie probability, so each tie is broken uniformly at random, giving a strict ranking, and we
maximize the Plackett-Luce log-likelihood averaged over N_BREAKS independent draws of the breaks (each ranking is entered N_BREAKS
times, each copy weighted 1 / N_BREAKS). A tied pair is then a coin flip in either order, i.e. half a win each.

Expected rank r(a | x): 1 + the expected number of other strategies ranked above a in a full ranking of all 22 strategies. Plackett-Luce
is consistent under restriction to a subset (Luce's choice axiom), so this needs only pairs, and it is exact:
        P(b above a) = exp(score_b) / (exp(score_a) + exp(score_b)),      r(a | x) = 1 + sum over b != a of P(b above a)
Lower = higher priority. This is also the expected mid-rank of a ranking in which ties are split evenly.

Moved from the forecasting study (studies/forecasting/src/ranking_model.py), which now imports it from here.
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

N_STRATEGIES = 22
SCORE_RIDGE = 0.0        # no penalty on strategy scores (the paper's setting; see 03b-validate-penalty.py)
N_BREAKS = 50            # random tie-breaks per ranking; tie-break noise in the expected rank is about 0.02 at 20 breaks, smaller here


def break_ties(tiers: list[list[list[int]]], rng: np.random.Generator) -> np.ndarray:
    """One random tie-break of every ranking: (n_rankings, n_shown) strategy indices, best first."""
    return np.array([[strategy for tier in ranking for strategy in rng.permutation(tier)] for ranking in tiers])


class Rankings:
    """A set of observed rankings that each rank the same number of strategies (e.g. 10 of the 22).

    ``tiers[i]`` is ranking i as a list of tiers of strategy indices. ``orders`` holds the n_breaks random tie-breaks of
    every ranking, (n_breaks * n_rankings, n_shown), and ``ranking_of_copy`` says which ranking each row came from."""

    def __init__(self, tiers: list[list[list[int]]], n_breaks: int = N_BREAKS, seed: int = 0, n_items: int = N_STRATEGIES):
        self.tiers = tiers
        self.n_items = n_items                     # size of the catalog (22 LVN strategies, 26 Johnson tips)
        self.n_rankings = len(tiers)
        self.n_shown = sum(len(tier) for tier in tiers[0])
        assert all(sum(len(tier) for tier in ranking) == self.n_shown for ranking in tiers), "rankings must all rank the same number of strategies"
        rng = np.random.default_rng(seed)
        self.orders = np.concatenate([break_ties(tiers, rng) for _ in range(n_breaks)])
        self.ranking_of_copy = np.tile(np.arange(self.n_rankings), n_breaks)
        self.n_breaks = n_breaks

    def penalized_loss_and_gradient(self, strategy_scores: np.ndarray, ranking_weights: np.ndarray, score_ridge: float = SCORE_RIDGE,
                                    shrink_toward: np.ndarray | None = None) -> tuple[float, np.ndarray]:
        """Negative weighted log-likelihood (averaged over the tie-breaks) plus the ridge penalty, and its gradient."""
        n = self.n_shown
        weight = ranking_weights[self.ranking_of_copy] / self.n_breaks                       # (copies,)
        score = strategy_scores[self.orders]                                                 # (copies, n): score at each position
        # log-sum-exp of the scores still available at each position: the position itself and everything below it
        log_available = np.logaddexp.accumulate(score[:, ::-1], axis=1)[:, ::-1]
        loglik = (weight[:, None] * (score - log_available)).sum()
        # P[c, j, k] = probability that position k is chosen at step j (k >= j), from the strategies still available
        step_probability = np.exp(score[:, None, :] - log_available[:, :, None]) * np.triu(np.ones((n, n)))[None]
        position_gradient = weight[:, None] * (1 - step_probability.sum(axis=1))             # chosen indicator minus expected, per position
        gradient = -np.bincount(self.orders.ravel(), weights=position_gradient.ravel(), minlength=self.n_items)
        deviation = strategy_scores if shrink_toward is None else strategy_scores - shrink_toward
        return -loglik + score_ridge / 2 * deviation @ deviation, gradient + score_ridge * deviation


def fit(rankings: Rankings, ranking_weights: np.ndarray | None = None, start: np.ndarray | None = None,
        score_ridge: float = SCORE_RIDGE, shrink_toward: np.ndarray | None = None) -> np.ndarray:
    """Maximum likelihood (ridge-penalized if score_ridge > 0). Returns the strategy scores (22,), centered to sum to zero.

    ranking_weights: how much each ranking counts (default 1 each; bootstrap resamples use counts).
    shrink_toward: pull strategy scores toward these scores instead of toward 0 (only matters when score_ridge > 0)."""
    ranking_weights = np.ones(rankings.n_rankings) if ranking_weights is None else np.asarray(ranking_weights, float)
    start = np.zeros(rankings.n_items) if start is None else start
    result = minimize(rankings.penalized_loss_and_gradient, start, args=(ranking_weights, score_ridge, shrink_toward), jac=True, method="L-BFGS-B")
    return result.x - result.x.mean() if shrink_toward is None else result.x      # scores are only defined up to a constant


# ---------------------------------------------------------------- expected rank

def pair_probabilities(strategy_scores: np.ndarray) -> np.ndarray:
    """P(b ranked above a) for every ordered pair, indexed [a, b]; the diagonal is meaningless and should be ignored."""
    return expit(strategy_scores[None, :] - strategy_scores[:, None])


def expected_rank(strategy_scores: np.ndarray) -> np.ndarray:
    """r(a | x) for every strategy: 1 + sum over the other strategies b of P(b above a). Exact under Plackett-Luce."""
    counted = pair_probabilities(strategy_scores)
    np.fill_diagonal(counted, 0)
    return 1 + counted.sum(axis=1)


def pairwise_accuracy(rankings: Rankings, strategy_scores: np.ndarray) -> float:
    """Share of strictly ordered pairs (a above b in a ranking, not tied) where the scores put a above b."""
    correct = total = 0
    for ranking in rankings.tiers:
        for upper_index, upper in enumerate(ranking):
            for lower in ranking[upper_index + 1:]:
                for a in upper:
                    for b in lower:
                        correct += strategy_scores[a] > strategy_scores[b]
                        total += 1
    return correct / total


# ---------------------------------------------------------------- uncertainty

def bootstrap_expected_ranks(rankings: Rankings, n_replicates: int, rng: np.random.Generator,
                             start_scores: np.ndarray | None = None, score_ridge: float = SCORE_RIDGE) -> np.ndarray:
    """Resample the rankings with replacement, refit, and recompute the expected ranks: (n_replicates, 22)."""
    out = np.zeros((n_replicates, rankings.n_items))
    for replicate in range(n_replicates):
        counts = np.bincount(rng.integers(rankings.n_rankings, size=rankings.n_rankings), minlength=rankings.n_rankings)
        out[replicate] = expected_rank(fit(rankings, counts.astype(float), start_scores, score_ridge=score_ridge))
    return out


@contextmanager
def worker_pool(n_workers: int):
    """A pool of worker processes, each limited to one numpy thread. Without the limit every worker starts its own
    multi-threaded matrix products and the processes fight over the same cores. The variables are set before the workers
    start (they only read them when they import numpy) and restored afterwards."""
    thread_variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS")
    saved = {name: os.environ.get(name) for name in thread_variables}
    os.environ.update({name: "1" for name in thread_variables})
    try:
        with ProcessPoolExecutor(n_workers) as pool:
            yield pool
    finally:
        for name, value in saved.items():
            os.environ.pop(name, None) if value is None else os.environ.__setitem__(name, value)


def fit_learner(rankings: Rankings, n_replicates: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One learner: fit this learner's rankings alone, then bootstrap.
    Returns (expected_rank (22,), bootstrap_expected_ranks (n_replicates, 22))."""
    scores = fit(rankings)
    bootstrap = bootstrap_expected_ranks(rankings, n_replicates, np.random.default_rng(seed), scores)
    return expected_rank(scores), bootstrap


def fit_all_learners(rankings_by_learner: dict[str, Rankings], n_replicates: int, n_workers: int = 1,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Expected ranks and bootstrap expected ranks for every learner, one learner per worker process.
    Returns (expected_ranks (n_learners, 22), bootstrap_expected_ranks (n_learners, n_replicates, 22)), in dict order.
    Each learner's bootstrap has its own seed, so the result does not depend on n_workers."""
    all_rankings = list(rankings_by_learner.values())
    seeds = [seed + learner_index for learner_index in range(len(all_rankings))]
    with worker_pool(n_workers) as pool:
        results = list(pool.map(fit_learner, all_rankings, [n_replicates] * len(all_rankings), seeds))
    return np.array([expected for expected, _ in results]), np.array([bootstrap for _, bootstrap in results])


def _canonical(name: str, catalog: list[str]) -> str:
    """Map a model's spelling of a strategy (case, '&' or '/' for 'and') to its name in the catalog."""
    slash_forms = {s.replace(" and ", "/").casefold(): s for s in catalog if " and " in s}
    name = name.strip()
    name = slash_forms.get(re.sub(r"\s*[/&]\s*", "/", name).casefold(), name)
    return {s.casefold(): s for s in catalog}.get(name.casefold(), name)


def parse_ranking(reply: str, shown: list[str]) -> list[list[str]]:
    """Reply text, one tier per line with ties joined by ' = ', -> list of tiers (strategy names), best first.
    Raises ValueError unless every shown strategy appears exactly once. Ties of any size are accepted."""
    tiers = []
    for line in reply.splitlines():
        line = re.sub(r"^\s*(?:[-*]\s*)?(?:\d+[.)]\s*)?", "", line.replace("**", "")).strip()     # strip "1." and bullets
        if line:
            tiers.append([_canonical(name, shown) for name in re.split(r"\s+=\s+", line) if name.strip()])
    placed = [strategy for tier in tiers for strategy in tier]
    if sorted(placed) != sorted(shown):
        raise ValueError("Expected every shown strategy exactly once")
    return tiers
