"""The packaged solo and pair policies of 10 learners (no API keys)."""

from __future__ import annotations

import json
from typing import Any

from ...examples import _examples_path, _load_contexts_jsonl, _load_tensor


def load_personalization_retention() -> dict[str, Any]:
    """Keys: ``contexts``, ``baseline``, ``monads``, ``dyads``, ``meta``."""
    root = _examples_path("personalization-retention")
    return {
        "contexts": _load_contexts_jsonl(root / "contexts.jsonl"),
        "baseline": _load_tensor(root / "baseline.npz"),
        "monads": _load_tensor(root / "monads.npz"),
        "dyads": _load_tensor(root / "dyads.npz"),
        "meta": json.loads((root / "meta.json").read_text()),
    }
