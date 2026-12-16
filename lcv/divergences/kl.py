"""KL divergence and its reverse-argument variant."""

import numpy as np
from scipy.special import xlogy


def kl_divergence(p: np.ndarray, q: np.ndarray, *, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    """D_KL(p || q)."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    q = np.clip(q, eps, None)
    return np.sum(xlogy(p, p) - xlogy(p, q), axis=axis)


def kl_divergence_gradient(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """d(KL(p || q)) / dq = -p / q."""
    return -p / q[None, :]


def reverse_kl_divergence(p: np.ndarray, q: np.ndarray, *, axis: int = -1) -> np.ndarray:
    """KL(q || p) -- p and q's roles swapped from the usual KL(p, q) convention."""
    return kl_divergence(q, p, axis=axis)


def reverse_kl_divergence_gradient(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """d(KL(q || p)) / dq = log(q / p) + 1."""
    return np.log(q[None, :] / p) + 1.0
