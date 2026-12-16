"""Resolve packaged asset paths via importlib.resources."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files
from pathlib import Path


@lru_cache(maxsize=1)
def assets_dir() -> Path:
    """Return the filesystem path to ``lcv._assets`` (works for editable and wheel installs)."""
    return Path(str(files("lcv").joinpath("_assets")))


def asset_path(*parts: str) -> Path:
    """Join path parts under the packaged assets directory."""
    return assets_dir().joinpath(*parts)
