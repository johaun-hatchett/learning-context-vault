"""Context perturbation helpers (distractors / leave-one-out).

``generate_loo_contexts`` is quarantined: it depended on removed loaders
(``load_mslq_characteristics`` / ``characterize_profile``). Use
``inject_distractors`` for distractor injection; LOO will return in a later pass.
"""

from __future__ import annotations

import json
import random
from typing import Dict, List

from .._paths import asset_path


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load_distractor_characteristics() -> Dict[str, str]:
    """Load distractor/junk characteristics (id → observation text)."""
    path = asset_path("distractors.jsonl")
    return {item["distractor"]: item["observation"] for item in _read_jsonl(path)}


DISTRACTOR2ID = {v: k for k, v in load_distractor_characteristics().items()}


def inject_distractors(context: dict, n_distractors: int = 0) -> dict:
    """Inject distractors into a context dict with a ``characteristics`` list."""
    noisy_context = context.copy()

    if n_distractors > 0:
        distractors_dict = load_distractor_characteristics()
        n_distractors = min(n_distractors, len(distractors_dict))
        distractors = list(distractors_dict.values())
        sampled_distractors = random.sample(distractors, n_distractors)
    else:
        sampled_distractors = []

    noisy_context["characteristics"] = noisy_context["characteristics"] + sampled_distractors
    random.shuffle(noisy_context["characteristics"])
    return noisy_context


def generate_loo_contexts(context: Dict) -> List[Dict]:
    """Leave-one-out context variants.

    Quarantined: needs a restored characteristic→construct map. Raises until then.
    """
    raise NotImplementedError(
        "generate_loo_contexts is quarantined pending restoration of "
        "MSLQ characteristic↔construct mappings. Use inject_distractors instead."
    )
