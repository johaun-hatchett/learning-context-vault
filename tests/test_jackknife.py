"""Tests for jackknife_mean / jackknife_correlation."""

from __future__ import annotations

import numpy as np
import pytest

from lcv.stats import jackknife_correlation, jackknife_mean


def test_jackknife_mean_matches_nanmean():
    rng = np.random.default_rng(0)
    n = 5
    mat = rng.random((n, n))
    est = jackknife_mean(mat, edges="triu")
    expected = float(np.nanmean(mat[np.triu_indices(n, k=1)]))
    assert est.estimate == pytest.approx(expected)
    assert est.se > 0
    assert est.df == n - 1


def test_jackknife_mean_ci_widens_with_alpha():
    mat = np.arange(16, dtype=float).reshape(4, 4)
    est = jackknife_mean(mat, edges="offdiag")
    ci_tight = est.confidence_interval(alpha=0.20)
    ci_wide = est.confidence_interval(alpha=0.01)
    assert (ci_wide.high - ci_wide.low) > (ci_tight.high - ci_tight.low)


def test_jackknife_ttest_alternatives():
    mat = np.array([
        [0, 1, 2, 3],
        [1, 0, 4, 5],
        [2, 4, 0, 6],
        [3, 5, 6, 0],
    ], dtype=float)
    est = jackknife_mean(mat, edges="offdiag")
    two = est.ttest_1samp(0.0, alternative="two-sided")
    greater = est.ttest_1samp(0.0, alternative="greater")
    less = est.ttest_1samp(0.0, alternative="less")
    assert greater.pvalue < two.pvalue
    assert less.pvalue > 0.9
    assert two.alternative == "two-sided"


def test_jackknife_correlation():
    n = 6
    x = np.outer(np.arange(n), np.ones(n))
    y = x.copy()
    est = jackknife_correlation(x, y, edges="triu")
    assert est.estimate == pytest.approx(1.0, abs=1e-6)


def test_jackknife_mean_edge_list():
    n = 4
    mat = np.zeros((n, n))
    mat[0, 1] = mat[1, 0] = 3.0
    mat[2, 3] = mat[3, 2] = 5.0
    est = jackknife_mean(mat, edges=[(0, 1), (2, 3)])
    assert est.estimate == pytest.approx(4.0)


def test_jackknife_mean_bool_mask():
    n = 4
    mat = np.arange(n * n, dtype=float).reshape(n, n)
    mask = ~np.eye(n, dtype=bool)
    est = jackknife_mean(mat, edges=mask)
    assert est.estimate == pytest.approx(float(np.nanmean(mat[mask])))
    assert est.se > 0
