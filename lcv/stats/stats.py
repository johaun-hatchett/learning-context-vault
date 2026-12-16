"""Jackknife inference for U-statistics over dependent pairs of sampling units."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable, Literal, NamedTuple, Union

import numpy as np
from scipy.stats import t as t_dist

Alternative = Literal["two-sided", "less", "greater"]
EdgeSpec = Union[Literal["offdiag", "triu"], np.ndarray, Sequence[tuple[int, int]]]


class ConfidenceInterval(NamedTuple):
    """Matches the return type of scipy's *Result.confidence_interval() methods."""
    low: float
    high: float

    def __repr__(self) -> str:
        return f"ConfidenceInterval(low={self.low:.4f}, high={self.high:.4f})"


@dataclass
class JackknifeEstimate:
    """Leave-one-unit-out jackknife point estimate and standard error."""

    estimate: float
    se: float
    df: int
    n_units: int

    def confidence_interval(self, *, alpha: float = 0.05) -> ConfidenceInterval:
        crit = t_dist.ppf(1 - alpha / 2, df=self.df)
        return ConfidenceInterval(
            low=self.estimate - crit * self.se,
            high=self.estimate + crit * self.se,
        )

    def ttest_1samp(
        self,
        popmean: float = 0.0,
        *,
        alternative: Alternative,
    ) -> "JackknifeTTestResult":
        if self.se <= 0 or not np.isfinite(self.se):
            raise ValueError(f"jackknife SE must be positive and finite, got {self.se}")
        t_stat = (self.estimate - popmean) / self.se
        pvalue = _pvalue_from_t(t_stat, df=self.df, alternative=alternative)
        return JackknifeTTestResult(
            statistic=t_stat,
            pvalue=pvalue,
            df=self.df,
            alternative=alternative,
            _estimate=self.estimate,
            _standard_error=self.se,
        )


@dataclass
class JackknifeTTestResult:
    """Jackknife one-sample t-test (Arvesen 1969 for U-statistics)."""

    statistic: float
    pvalue: float
    df: int
    alternative: Alternative
    _estimate: float
    _standard_error: float

    def confidence_interval(self, confidence_level: float = 0.95) -> ConfidenceInterval:
        alpha = 1 - confidence_level
        crit = t_dist.ppf(1 - alpha / 2, df=self.df)
        return ConfidenceInterval(
            low=self._estimate - crit * self._standard_error,
            high=self._estimate + crit * self._standard_error,
        )


def _pvalue_from_t(t_stat: float, *, df: int, alternative: Alternative) -> float:
    if alternative == "two-sided":
        return float(2 * t_dist.sf(abs(t_stat), df=df))
    if alternative == "greater":
        return float(t_dist.sf(t_stat, df=df))
    if alternative == "less":
        return float(t_dist.cdf(t_stat, df=df))
    raise ValueError(f"unknown alternative: {alternative!r}")


def _jackknife_loo(
    n_units: int,
    evaluate_subset: Callable[[np.ndarray], float],
) -> JackknifeEstimate:
    all_units = np.arange(n_units)
    estimate = float(evaluate_subset(all_units))

    jack = np.array([
        float(evaluate_subset(np.delete(all_units, k))) for k in range(n_units)
    ])
    jack_mean = jack.mean()
    se = float(np.sqrt((n_units - 1) / n_units * np.sum((jack - jack_mean) ** 2)))
    return JackknifeEstimate(
        estimate=estimate,
        se=se,
        df=int(n_units - 1),
        n_units=n_units,
    )


def _edge_mask(n: int, edges: EdgeSpec) -> np.ndarray:
    # Check ndarray before string equality — `mask == "offdiag"` yields an array
    # and `if array:` raises "truth value is ambiguous".
    if isinstance(edges, np.ndarray):
        mask = np.asarray(edges, dtype=bool)
        if mask.shape != (n, n):
            raise ValueError(f"edge mask shape {mask.shape} != ({n}, {n})")
        return mask
    if isinstance(edges, str):
        if edges == "offdiag":
            return ~np.eye(n, dtype=bool)
        if edges == "triu":
            return np.triu(np.ones((n, n), dtype=bool), k=1)
        raise ValueError(f"unknown edges spec: {edges!r}")
    mask = np.zeros((n, n), dtype=bool)
    for pair in edges:
        i, j = int(pair[0]), int(pair[1])
        mask[i, j] = True
    return mask


def _masked_values(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = np.asarray(mat, dtype=float)[mask]
    return vals[np.isfinite(vals)]


def jackknife_mean(
    values: np.ndarray,
    *,
    edges: EdgeSpec = "offdiag",
) -> JackknifeEstimate:
    """Vertex jackknife of the mean over selected entries in a pairwise matrix."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"values must be square 2-D, got shape {values.shape}")
    n = values.shape[0]
    base_mask = _edge_mask(n, edges)

    def evaluate_subset(units: np.ndarray) -> float:
        unit_set = set(int(u) for u in units)
        sub_mask = base_mask.copy()
        for i in range(n):
            if i not in unit_set:
                sub_mask[i, :] = False
                sub_mask[:, i] = False
        vals = _masked_values(values, sub_mask)
        if vals.size == 0:
            return float("nan")
        return float(vals.mean())

    return _jackknife_loo(n, evaluate_subset)


def jackknife_correlation(
    x: np.ndarray,
    y: np.ndarray,
    *,
    edges: EdgeSpec = "offdiag",
) -> JackknifeEstimate:
    """Vertex jackknife of Pearson correlation over paired matrix entries."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[0] != x.shape[1]:
        raise ValueError(f"x and y must be the same square 2-D shape, got {x.shape} and {y.shape}")
    n = x.shape[0]
    base_mask = _edge_mask(n, edges)

    def evaluate_subset(units: np.ndarray) -> float:
        unit_set = set(int(u) for u in units)
        sub_mask = base_mask.copy()
        for i in range(n):
            if i not in unit_set:
                sub_mask[i, :] = False
                sub_mask[:, i] = False
        xv = np.asarray(x, dtype=float)[sub_mask]
        yv = np.asarray(y, dtype=float)[sub_mask]
        finite = np.isfinite(xv) & np.isfinite(yv)
        xv, yv = xv[finite], yv[finite]
        if xv.size < 2:
            return float("nan")
        if np.std(xv) < 1e-15 or np.std(yv) < 1e-15:
            return float("nan")
        return float(np.corrcoef(xv, yv)[0, 1])

    return _jackknife_loo(n, evaluate_subset)
