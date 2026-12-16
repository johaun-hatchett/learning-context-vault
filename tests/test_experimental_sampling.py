"""Simulated trials (pick k of |A| without replacement) reproduce the policy they are given."""

from __future__ import annotations

import numpy as np
import pytest

from lcv.experimental.social.analysis import (
    _weighted_sample_without_replacement,
    calibrated_sampling_weights,
    inclusion_probabilities,
)

K = 5


def _policies(n: int, seed: int = 0) -> np.ndarray:
    """Smoothed 50-trial policies over 22 strategies, as in the study."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        picks = rng.dirichlet(np.full(22, 0.3))
        c = np.zeros(22)
        for _ in range(50):
            c[rng.choice(22, K, replace=False, p=picks)] += 1
        out.append((c + 0.5) / (c + 0.5).sum())
    return np.array(out)


def _simulated_policy(weights: np.ndarray, n: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = _weighted_sample_without_replacement(np.repeat(weights[None], n, axis=0), K, n, rng)
    return draws.mean(axis=0) / K


def test_inclusion_probabilities_sum_to_k():
    assert np.allclose(inclusion_probabilities(_policies(6), K).sum(axis=-1), K, atol=1e-5)


def test_inclusion_probabilities_match_simulation():
    pi = _policies(1)[0]
    assert np.abs(_simulated_policy(pi, 200_000) * K - inclusion_probabilities(pi, K)).max() < 0.006


def test_uncalibrated_weights_flatten_the_policy():
    pi = _policies(1)[0]
    sim = _simulated_policy(pi, 200_000)
    assert sim.max() < 0.95 * pi.max()


@pytest.mark.parametrize("seed", [0, 1])
def test_calibrated_weights_recover_the_policy(seed):
    pi = _policies(1, seed)[0]
    w = calibrated_sampling_weights(pi, K)
    assert np.abs(inclusion_probabilities(w, K) / K - pi).max() < 1e-4
    assert np.abs(_simulated_policy(w, 200_000) - pi).max() < 0.0015


def test_uniform_policy_is_its_own_calibration():
    pi = np.full(22, 1 / 22)
    assert np.allclose(calibrated_sampling_weights(pi, K), pi)


def test_unreachable_target_is_capped():
    # one strategy wants 0.3 > 1/k: it is picked every trial, the rest share the other slots
    pi = np.full(22, 0.7 / 21)
    pi[0] = 0.3
    incl = inclusion_probabilities(calibrated_sampling_weights(pi, K), K)
    assert incl[0] > 0.999
    assert np.allclose(incl[1:], (K - 1) / 21, atol=1e-3)


def test_capped_policy_survives_simulation():
    # capping gives the rest tiny weights; their keys must not underflow and tie
    pi = np.full(22, 0.7 / 21)
    pi[0] = 0.3
    sim = _simulated_policy(calibrated_sampling_weights(pi, K), 100_000)
    assert abs(sim[0] - 1 / K) < 1e-3
    assert np.abs(sim[1:] - (1 - 1 / K) / 21).max() < 0.002
