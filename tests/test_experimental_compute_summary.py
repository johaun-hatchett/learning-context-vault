"""Tests for jackknife-based compute_summary."""

from __future__ import annotations

import numpy as np
import pytest

from lcv.experimental.social.analysis import CompromiseSummary, compute_summary
from lcv.stats import ConfidenceInterval, jackknife_mean


def _toy_losses(n: int = 4) -> np.ndarray:
    """(n, n, 2) losses with a clear overall/pairwise winner pattern off-diagonal."""
    losses = np.full((n, n, 2), np.nan)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (i + j) % 3 == 0:
                losses[i, j] = [0.4, 0.1]
            else:
                losses[i, j] = [0.1, 0.3]
    return losses


def test_compute_summary_matches_jackknife_mean():
    losses = _toy_losses()
    edges = ~np.eye(losses.shape[0], dtype=bool)
    methods = ["a", "b"]
    summary = compute_summary(losses, methods, edges=edges, alpha=0.05)

    assert isinstance(summary, CompromiseSummary)
    for i, method in enumerate(methods):
        loss_est = jackknife_mean(losses[..., i], edges=edges)
        loss_row = summary.loss.loc[method]
        assert loss_row["estimate"] == pytest.approx(loss_est.estimate)
        assert loss_row["se"] == pytest.approx(loss_est.se)
        assert isinstance(loss_row["ci"], ConfidenceInterval)
        assert loss_row["ci"] == loss_est.confidence_interval(alpha=0.05)

        finite_all = np.all(np.isfinite(losses), axis=-1)
        winners = np.full(losses.shape[:2], -1, dtype=int)
        winners[finite_all] = np.argmin(losses[finite_all], axis=-1)
        overall = np.where(finite_all, (winners == i).astype(float), np.nan)
        win_est = jackknife_mean(overall, edges=edges)
        win_row = summary.overall_win.loc[method]
        assert win_row["estimate"] == pytest.approx(win_est.estimate)
        assert win_row["se"] == pytest.approx(win_est.se)
        assert win_row["ci"] == win_est.confidence_interval(alpha=0.05)

    li, lj = losses[..., 0], losses[..., 1]
    comparable = np.isfinite(li) & np.isfinite(lj)
    beat = np.where(comparable, (li < lj).astype(float), np.nan)
    pair_est = jackknife_mean(beat, edges=edges)
    pair_row = summary.pairwise_win.loc[("a", "b")]
    assert pair_row["estimate"] == pytest.approx(pair_est.estimate)
    assert pair_row["se"] == pytest.approx(pair_est.se)
    assert pair_row["ci"] == pair_est.confidence_interval(alpha=0.05)


def test_compute_summary_empty_mask():
    losses = _toy_losses(n=3)
    edges = np.zeros((3, 3), dtype=bool)
    summary = compute_summary(losses, ["a", "b"], edges=edges)
    assert list(summary.loss.index) == ["a", "b"]
    assert summary.loss["estimate"].isna().all()
    assert summary.overall_win["estimate"].isna().all()
    assert ("a", "b") in summary.pairwise_win.index
    assert np.isnan(summary.pairwise_win.loc[("a", "b"), "estimate"])


def test_compute_summary_rejects_nonsquare():
    with pytest.raises(ValueError, match="\\(n, n, n_methods\\)"):
        compute_summary(np.zeros((2, 3, 2)), ["a", "b"], edges="offdiag")
