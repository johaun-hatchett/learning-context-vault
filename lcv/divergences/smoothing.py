"""Turning raw counts into smoothed, normalized policies.

Prefer ``CountTensor.normalize(pseudocount=...)`` when you already have counts.
This module re-exports the array helper for raw ndarrays (e.g. GOF simulations).
"""

from __future__ import annotations

from ..estimate.tensor import normalize

__all__ = ["normalize"]
