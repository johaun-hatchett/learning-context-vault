"""Shared characteristic type for learning contexts (profile-agnostic)."""

from __future__ import annotations

from typing import NamedTuple


class Characteristic(NamedTuple):
    """One characteristic statement, tagged with the construct/factor it came from."""

    construct: str
    observation: str
