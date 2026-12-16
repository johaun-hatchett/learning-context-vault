"""Count and policy tensors over instructional strategies.

``CountTensor`` holds raw trial counts; ``PolicyTensor`` holds probabilities.
Both require a leading-axis ``observed`` mask. Iterate observed cells with
``items()`` → ``(index_tuple, vector)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from reprlib import Repr
from typing import Iterator, Sequence, Union

import numpy as np


def normalize(
    counts: np.ndarray,
    *,
    pseudocount: float = 0.0,
    axis: int = -1,
) -> np.ndarray:
    """Convert counts to a probability distribution, with optional additive smoothing."""
    counts = np.asarray(counts, dtype=float) + pseudocount
    return counts / counts.sum(axis=axis, keepdims=True)


def all_observed(leading_shape: tuple[int, ...]) -> np.ndarray:
    """Bool mask of all-True with shape ``leading_shape`` (0-d ``True`` if empty)."""
    if not leading_shape:
        return np.asarray(True)
    return np.ones(leading_shape, dtype=bool)


def _validate_observed(data: np.ndarray, observed: np.ndarray) -> np.ndarray:
    observed = np.asarray(observed)
    expected = data.shape[:-1]
    if observed.shape != expected:
        raise ValueError(
            f"observed shape {observed.shape} != leading shape {expected}"
        )
    if observed.dtype != bool:
        observed = observed.astype(bool)
    return observed


def _items(data: np.ndarray, observed: np.ndarray) -> Iterator[tuple[tuple[int, ...], np.ndarray]]:
    if data.ndim == 1:
        if bool(np.asarray(observed)):
            yield (), np.asarray(data, dtype=float)
        return
    for idx, vec in zip(np.argwhere(observed), data[observed]):
        yield tuple(int(i) for i in idx), np.asarray(vec, dtype=float)


@dataclass(frozen=True)
class CountTensor:
    """Raw count distribution(s) over instructional strategies."""

    counts: np.ndarray
    support: np.ndarray
    observed: np.ndarray

    def __post_init__(self) -> None:
        counts = np.asarray(self.counts, dtype=float)
        support = np.asarray(self.support)
        if support.ndim != 1:
            raise ValueError(f"support must be 1-D, got shape {support.shape}")
        if counts.shape[-1] != len(support):
            raise ValueError(
                f"counts last axis {counts.shape[-1]} != len(support) {len(support)}"
            )
        observed = _validate_observed(counts, self.observed)
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "observed", observed)

    @property
    def shape(self) -> tuple:
        return self.counts.shape

    @property
    def n_strategies(self) -> int:
        return int(self.support.shape[0])

    def normalize(self, *, pseudocount: float = 0.0, axis: int = -1) -> "PolicyTensor":
        """Laplace-smooth observed cells into a ``PolicyTensor`` of probabilities."""
        if pseudocount < 0:
            raise ValueError(f"pseudocount must be >= 0, got {pseudocount}")
        probs = np.zeros_like(self.counts, dtype=float)
        if self.counts.ndim == 1:
            if bool(self.observed):
                probs[:] = normalize(self.counts, pseudocount=pseudocount, axis=axis)
        else:
            smoothed = normalize(
                self.counts[self.observed], pseudocount=pseudocount, axis=axis
            )
            probs[self.observed] = smoothed
        return PolicyTensor(probs=probs, support=self.support, observed=self.observed.copy(), pseudocount=pseudocount, total_counts=self.counts.sum(axis=axis, keepdims=True))

    def items(self) -> Iterator[tuple[tuple[int, ...], np.ndarray]]:
        """Yield ``(index_tuple, count_vector)`` for each observed cell."""
        yield from _items(self.counts, self.observed)

    def __array__(self, dtype=None) -> np.ndarray:
        return np.asarray(self.counts, dtype=dtype)

    def __getitem__(self, key) -> Union["CountTensor", np.ndarray]:
        sliced = self.counts[key]
        if not isinstance(sliced, np.ndarray):
            return sliced
        if sliced.ndim >= 1 and sliced.shape[-1] == self.n_strategies:
            if sliced.ndim == 1:
                return sliced
            # Fancy / multi-index leading slice: rebuild observed for the result shape.
            obs = self.observed[key]
            if not isinstance(obs, np.ndarray):
                obs = np.asarray(obs)
            if obs.shape != sliced.shape[:-1]:
                obs = all_observed(sliced.shape[:-1])
            return CountTensor(counts=sliced, support=self.support, observed=obs)
        return sliced

    @classmethod
    def from_ranked(
        cls,
        ranked_lists: Sequence[Sequence[str]],
        support: Sequence[str],
        *,
        n_selected: int | None = None,
    ) -> "CountTensor":
        """Aggregate ranked strategy lists into a single ``(S,)`` count vector."""
        support_arr = np.asarray(list(support), dtype=str)
        index = {name: i for i, name in enumerate(support_arr)}
        counts = np.zeros(len(support_arr), dtype=float)
        for ranked in ranked_lists:
            chosen = list(ranked)
            if n_selected is not None:
                chosen = chosen[:n_selected]
            for name in chosen:
                if name in index:
                    counts[index[name]] += 1
        return cls(counts=counts, support=support_arr, observed=all_observed(()))

    @classmethod
    def stack(cls, policies: Sequence["CountTensor"]) -> "CountTensor":
        """Stack ``(S,)`` count tensors into ``(n, S)`` (supports must match)."""
        if not policies:
            raise ValueError("stack requires at least one CountTensor")
        support = policies[0].support
        for p in policies[1:]:
            if not np.array_equal(p.support, support):
                raise ValueError("all CountTensors must share the same support")
            if p.counts.ndim != 1:
                raise ValueError("stack expects 1-D count vectors")
        counts = np.stack([p.counts for p in policies], axis=0)
        observed = np.array([bool(np.asarray(p.observed)) for p in policies], dtype=bool)
        return cls(counts=counts, support=support, observed=observed)


@dataclass(frozen=True)
class PolicyTensor:
    """Probability distribution(s) over instructional strategies."""

    probs: np.ndarray
    support: np.ndarray
    observed: np.ndarray
    pseudocount: float = field(repr=False)
    total_counts: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        probs = np.asarray(self.probs, dtype=float)
        support = np.asarray(self.support)
        if support.ndim != 1:
            raise ValueError(f"support must be 1-D, got shape {support.shape}")
        if probs.shape[-1] != len(support):
            raise ValueError(
                f"probs last axis {probs.shape[-1]} != len(support) {len(support)}"
            )
        observed = _validate_observed(probs, self.observed)
        object.__setattr__(self, "probs", probs)
        object.__setattr__(self, "support", support)
        object.__setattr__(self, "observed", observed)

    @property
    def shape(self) -> tuple:
        return self.probs.shape

    @property
    def n_strategies(self) -> int:
        return int(self.support.shape[0])

    def unnormalize(self) -> "CountTensor":
        """Reverse the pseudocount smoothing."""
        counts = self.probs * (self.total_counts + self.pseudocount * self.n_strategies) - self.pseudocount
        return CountTensor(counts=counts.astype(int), support=self.support, observed=self.observed)

    def indices(self) -> Iterator[tuple[int, ...]]:
        yield from np.argwhere(self.observed)
    
    def items(self) -> Iterator[tuple[tuple[int, ...], np.ndarray]]:
        """Yield ``(index_tuple, probability_vector)`` for each observed cell."""
        yield from _items(self.probs, self.observed)

    def __array__(self, dtype=None) -> np.ndarray:
        return np.asarray(self.probs, dtype=dtype)

    def __getitem__(self, key) -> Union["PolicyTensor", np.ndarray]:
        sliced = self.probs[key]
        sliced_total_counts = self.total_counts[key]
        if not isinstance(sliced, np.ndarray):
            return sliced
        if sliced.ndim >= 1 and sliced.shape[-1] == self.n_strategies:
            if sliced.ndim == 1:
                return sliced
            obs = self.observed[key]
            if not isinstance(obs, np.ndarray):
                obs = np.asarray(obs)
            if obs.shape != sliced.shape[:-1]:
                obs = all_observed(sliced.shape[:-1])
            return PolicyTensor(probs=sliced, support=self.support, observed=obs, pseudocount=self.pseudocount, total_counts=sliced_total_counts)
        return sliced
