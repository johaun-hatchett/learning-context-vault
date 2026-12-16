"""Squared Hellinger distance."""

import numpy as np


def hellinger_squared_distance(p: np.ndarray, q: np.ndarray, *, axis: int = -1) -> np.ndarray:
    return np.sum((np.sqrt(p) - np.sqrt(q)) ** 2, axis=axis) / 2


def hellinger_squared_distance_gradient(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """d(H^2(p, q)) / dq = 0.5 * (1 - sqrt(p / q))."""
    return 0.5 * (1.0 - np.sqrt(p / q[None, :]))
