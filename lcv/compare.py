"""Compare instructional policies (divergence summaries)."""

from __future__ import annotations

import numpy as np

from .divergences import (
    hellinger_squared_distance,
    js_divergence,
    jeffreys_divergence,
    kl_divergence,
    total_variation_distance,
)
from .estimate.tensor import CountTensor, PolicyTensor, normalize as normalize_counts


def compare_policies(
    p: CountTensor | PolicyTensor | np.ndarray,
    q: CountTensor | PolicyTensor | np.ndarray,
    *,
    normalize: bool = True,
    pseudocount: float = 0.0,
) -> dict[str, float]:
    """Summarize how two policies differ (last-axis strategy distributions).

    Accepts ``CountTensor``, ``PolicyTensor``, or raw arrays. When ``normalize`` is
    true (default), counts are turned into probabilities on the last axis (with
    optional ``pseudocount`` Laplace smoothing) before measuring divergences.
    ``PolicyTensor`` inputs are already probabilities — pass ``normalize=False``
    or leave ``normalize=True`` with ``pseudocount=0`` (identity).
    """

    def _prepare(x: CountTensor | PolicyTensor | np.ndarray) -> np.ndarray:
        if isinstance(x, CountTensor):
            if normalize:
                return np.asarray(x.normalize(pseudocount=pseudocount))
            return np.asarray(x.counts, dtype=float)
        if isinstance(x, PolicyTensor):
            if normalize and pseudocount != 0:
                raise ValueError(
                    "PolicyTensor is already normalized; use normalize=False "
                    "or pseudocount=0"
                )
            return np.asarray(x.probs, dtype=float)
        arr = np.asarray(x, dtype=float)
        if normalize:
            return normalize_counts(arr, pseudocount=pseudocount)
        return arr

    pv = _prepare(p)
    qv = _prepare(q)

    # Reduce to mean over leading dims when comparing batches to a single vector
    if pv.ndim > 1 and qv.ndim == 1:
        qv = np.broadcast_to(qv, pv.shape)
    if qv.ndim > 1 and pv.ndim == 1:
        pv = np.broadcast_to(pv, qv.shape)

    def _mean_metric(fn) -> float:
        if pv.ndim == 1:
            return float(fn(pv, qv))
        flat_p = pv.reshape(-1, pv.shape[-1])
        flat_q = qv.reshape(-1, qv.shape[-1])
        return float(np.mean([fn(a, b) for a, b in zip(flat_p, flat_q)]))

    return {
        "kl": _mean_metric(kl_divergence),
        "reverse_kl": _mean_metric(lambda a, b: kl_divergence(b, a)),
        "js": _mean_metric(js_divergence),
        "jeffreys": _mean_metric(jeffreys_divergence),
        "hellinger_squared": _mean_metric(hellinger_squared_distance),
        "tvd": _mean_metric(total_variation_distance),
    }
