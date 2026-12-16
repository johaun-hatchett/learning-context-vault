"""Jeffreys divergence (symmetrized KL).

No closed-form frontier point exists: the weighted-utilitarian stationarity condition mixes a
1/pi term (from KL(p,pi)) with a log(pi) term (from KL(pi,p)) into one transcendental equation
per action. `frontier_policy` falls back to a numerical sub-solve for this method.
"""

import numpy as np

from .kl import kl_divergence


def jeffreys_divergence(p: np.ndarray, q: np.ndarray, *, axis: int = -1) -> np.ndarray:
    """Jeffreys(p, q) = KL(p || q) + KL(q || p)."""
    return kl_divergence(p, q, axis=axis) + kl_divergence(q, p, axis=axis)


def jeffreys_divergence_gradient(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """d(Jeffreys(p, q)) / dq = -p/q + log(q/p) + 1."""
    return -p / q[None, :] + np.log(q[None, :] / p) + 1.0
