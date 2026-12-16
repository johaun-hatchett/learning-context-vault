"""Locate the research workspace (the folder with ``pyproject.toml`` and ``studies/``)."""

from __future__ import annotations

import sys
from pathlib import Path


def repo_root(start: Path | None = None) -> Path:
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "studies").is_dir():
            return candidate
    raise RuntimeError(f"Could not locate repo root from {here}")


def bootstrap(*, start: Path | None = None) -> Path:
    """Add repo root to ``sys.path`` and return it."""
    root = repo_root(start)
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    return root
