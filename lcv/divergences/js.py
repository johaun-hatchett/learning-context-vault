"""Jensen-Shannon divergence.

No closed-form frontier point exists: each learner's m_i = (p_i + pi) / 2 depends on pi
differently, so the weighted-utilitarian stationarity condition is a sum of log(p_i,a + pi_a)
terms -- separable per action given the simplex Lagrange multiplier, but still needs
root-finding. `frontier_policy` falls back to a numerical sub-solve for this method.
"""

import numpy as np

from .kl import kl_divergence


def js_divergence(p: np.ndarray, q: np.ndarray, *, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """JS(p, q) = 0.5 KL(p, m) + 0.5 KL(q, m), m = (p + q) / 2."""
    m = (p + q) / 2
    return (kl_divergence(p, m, axis=axis, eps=eps) + kl_divergence(q, m, axis=axis, eps=eps)) / 2


def js_divergence_gradient(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """d(JS(p, q)) / dq = 0.5 * log(q / m), m = (p + q) / 2."""
    m = (p + q[None, :]) / 2
    return 0.5 * np.log(q[None, :] / m)
