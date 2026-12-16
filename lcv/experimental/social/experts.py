"""Expert-preference individual policies: same shape/semantics as LLM solo policies,
but derived from human SME annotations — drop-in for ``compromise_policies`` /
``BargainingSolver`` in place of estimated individual policies.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ...stats.experts import get_expert_policy
from ...data.loaders import load_instructional_strategies
from ...divergences import normalize


def expert_individual_policies(contexts: Sequence, *, pseudocount: float = 0.5) -> np.ndarray:
    """Build the expert-preference analogue of estimated individual policies.

    For each context, pools both SMEs' top-5 picks across every characteristic in that context
    (via ``get_expert_policy``) into a smoothed, normalized policy over the strategy catalog.

    ``pseudocount`` should match whatever smoothing was used to build the LLM's own individual
    policies so the two are on the same footing when compared or fed into the same game.
    """
    strategies = load_instructional_strategies()
    counts = []
    for context in contexts:
        policy = get_expert_policy(context)
        if policy.index.tolist() != strategies:
            raise ValueError(
                "get_expert_policy returned strategies in an unexpected order or vocabulary "
                "(e.g. an expert-picked strategy name not in data/strategies.json) -- expert and "
                "LLM policies must share the same strategy ordering to be compared."
            )
        counts.append(policy.values)

    return normalize(np.stack(counts).astype(float), pseudocount=pseudocount)


# Back-compat alias
expert_marginal_policies = expert_individual_policies
