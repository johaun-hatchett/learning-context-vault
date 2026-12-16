"""Total variation distance."""

import numpy as np


def total_variation_distance(p: np.ndarray, q: np.ndarray, *, axis: int = -1) -> np.ndarray:
    return np.sum(np.abs(p - q), axis=axis) / 2
