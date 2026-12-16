from __future__ import annotations

from functools import lru_cache
from typing import Literal, Optional

import numpy as np
import pandas as pd
import scipy.stats as stats
from numpy.typing import NDArray

from .data import MSLQ


Array = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@lru_cache(maxsize=1)
def _cholesky() -> np.ndarray:
    return np.linalg.cholesky(MSLQ().constructs.correlations)


def _k() -> int:
    return len(MSLQ().constructs.names)


def sample(
    n: int = 1,
    *,
    method: Literal["iid", "qmc"] = "iid",
    rng: Optional[np.random.Generator] = None,
) -> Array:
    """Draw n latent vectors: shape (n, k), or (k,) if n == 1.

    method="iid" (default): iid standard normal
    method="qmc": a scrambled Sobol sequence offering better aggregate spread for a fixed n at the cost of draws no longer being independent of each other; works best when n is a power of 2
    """
    rng = rng if rng is not None else np.random.default_rng()

    if method == "iid":
        z = rng.standard_normal((n, _k()))
    elif method == "qmc":
        seed = rng.integers(2**32)
        sampler = stats.qmc.Sobol(d=_k(), scramble=True, seed=seed)
        z = stats.norm.ppf(sampler.random(n))
    else:
        raise ValueError(f"unknown method {method!r}, expected 'iid' or 'qmc'")

    return z[0] if n == 1 else z


def decode(z: Array) -> Array:
    """Decode: correlate (y = Lz), then unstandardize and clip to the 1-7 Likert scale."""
    mslq = MSLQ()
    L = _cholesky()
    y = z @ L.T
    x = mslq.constructs.means + y * mslq.constructs.stds
    return np.clip(x, 1, 7)


def encode(x: Array) -> Array:
    """Encode: standardize, then whiten (z = L^{-1} y)."""
    mslq = MSLQ()
    y = (x - mslq.constructs.means) / mslq.constructs.stds
    L = _cholesky()
    return np.linalg.solve(L, y.T).T if y.ndim == 2 else np.linalg.solve(L, y)


def _percentile_frame(z: Array) -> pd.DataFrame:
    z = np.asarray(z, dtype=float)
    if z.ndim == 1:
        z = z.reshape(1, -1)
    y = z @ _cholesky().T
    return pd.DataFrame(stats.norm.cdf(y), columns=MSLQ().constructs.names)


class Condition:
    """Deferred pool filter over MSLQ construct percentiles.

    Compose with ``|``, ``&``, ``~``, then apply::

        keep = where("test_anxiety <= 0.9") | where("self_efficacy >= 0.5")
        sample = keep(pool)       # filtered latent rows
        mask = keep.mask(pool)    # bool over rows
    """

    def __init__(
        self,
        expr: Optional[str] = None,
        *,
        left: Optional["Condition"] = None,
        right: Optional["Condition"] = None,
        op: Optional[Literal["or", "and", "not"]] = None,
    ) -> None:
        if expr is not None:
            if left is not None or right is not None or op is not None:
                raise ValueError("leaf Condition takes only expr")
            self._expr = expr
            self._left = None
            self._right = None
            self._op = None
        else:
            if op is None or left is None:
                raise ValueError("compound Condition requires op and left")
            if op != "not" and right is None:
                raise ValueError(f"compound Condition op={op!r} requires right")
            if op == "not" and right is not None:
                raise ValueError("not Condition takes only left")
            self._expr = None
            self._left = left
            self._right = right
            self._op = op

    def mask(self, z: Array) -> BoolArray:
        """Boolean selector over latent rows whose construct percentiles satisfy this condition."""
        z = np.asarray(z, dtype=float)
        single = z.ndim == 1
        if self._expr is not None:
            out = _percentile_frame(z).eval(self._expr).to_numpy().astype(bool)
        elif self._op == "not":
            assert self._left is not None
            out = ~self._left.mask(z)
        elif self._op == "or":
            assert self._left is not None and self._right is not None
            out = self._left.mask(z) | self._right.mask(z)
        elif self._op == "and":
            assert self._left is not None and self._right is not None
            out = self._left.mask(z) & self._right.mask(z)
        else:
            raise RuntimeError(f"invalid Condition op {self._op!r}")
        return out[0] if single else out

    def __call__(self, z: Array) -> Array:
        """Return the filtered latent sample ``z[self.mask(z)]``."""
        z = np.asarray(z, dtype=float)
        single = z.ndim == 1
        z2 = z.reshape(1, -1) if single else z
        out = z2[self.mask(z2)]
        if single:
            return out[0] if len(out) else out.reshape(0, z2.shape[-1])
        return out

    def __or__(self, other: "Condition") -> "Condition":
        if not isinstance(other, Condition):
            return NotImplemented
        return Condition(left=self, right=other, op="or")

    def __and__(self, other: "Condition") -> "Condition":
        if not isinstance(other, Condition):
            return NotImplemented
        return Condition(left=self, right=other, op="and")

    def __invert__(self) -> "Condition":
        return Condition(left=self, op="not")

    def __repr__(self) -> str:
        if self._expr is not None:
            return f"Condition({self._expr!r})"
        if self._op == "not":
            return f"~{self._left!r}"
        assert self._left is not None and self._right is not None
        sym = "|" if self._op == "or" else "&"
        return f"({self._left!r} {sym} {self._right!r})"


def where(condition: str) -> Condition:
    """Build a deferred pool filter from a pandas-eval percentile expression."""
    return Condition(condition)


def conditional_mask(z: Array, condition: str) -> BoolArray:
    """Boolean mask selecting the z whose construct percentiles satisfy the given condition.

    Eager shorthand for ``where(condition).mask(z)``.
    """
    return where(condition).mask(z)


def select_top_k(z: Array, k: int) -> Array:
    """Boolean mask over the ``k`` most mutually non-redundant, individually atypical constructs.

    Greedy: pick the most atypical construct first, then repeatedly pick whichever remaining
    construct has the largest conditional deviation given those already chosen (via the
    correlation matrix) — i.e. the most new information, not just the next-largest raw deviation.
    """
    R = MSLQ().constructs.correlations
    x = z @ _cholesky().T # apply correlations
    n = len(x)

    chosen: list = []
    remaining = list(range(n))
    for _ in range(min(k, n)):
        best_i, best_score = None, -1.0
        for i in remaining:
            if not chosen:
                resid = x[i]
            else:
                R_iS = R[i, chosen]
                R_SS_inv = np.linalg.inv(R[np.ix_(chosen, chosen)])
                cond_mean = R_iS @ R_SS_inv @ x[chosen]
                cond_var = 1 - R_iS @ R_SS_inv @ R_iS
                resid = (x[i] - cond_mean) / np.sqrt(max(cond_var, 1e-9))
            if abs(resid) > best_score:
                best_score, best_i = abs(resid), i
        chosen.append(best_i)
        remaining.remove(best_i)

    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    return mask
