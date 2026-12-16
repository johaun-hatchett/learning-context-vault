"""MSLQ (Motivated Strategies for Learning Questionnaire) profile suite."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ...context.core import Learner
from ...llm import LLMConfig
from . import latent
from .data import MSLQ, MSLQConstruct, ConstructStats, ItemStats
from .generation import (
    INSTRUMENT_ITEM_TEMPLATE,
    INSTRUMENT_PREAMBLE,
    generate_learner_characteristics,
    generate_responses,
    instrument_characteristics,
    instrument_item_ratings,
)

# Re-export common latent ops at suite top level
sample = latent.sample
encode = latent.encode
decode = latent.decode
where = latent.where
Condition = latent.Condition
conditional_mask = latent.conditional_mask
select_top_k = latent.select_top_k


def construct_names() -> list[str]:
    """Canonical MSLQ construct axis (aligns with ``select_top_k``)."""
    return list(MSLQ().constructs.names)


def learner_from_latent(
    z: np.ndarray,
    name: str,
    *,
    llm_config: Optional[LLMConfig] = None,
) -> Learner:
    """Build a ``Learner`` from an MSLQ latent vector (synthesizes characteristics)."""
    return Learner(
        name=name,
        embedding=z,
        characteristics=generate_learner_characteristics(z, llm_config=llm_config),
    )


def sample_learner(
    *,
    name: Optional[str] = None,
    llm_config: Optional[LLMConfig] = None,
    rng: Optional[np.random.Generator] = None,
) -> Learner:
    """Sample a fresh MSLQ learner (latent draw + characteristic synthesis)."""
    return learner_from_latent(
        latent.sample(rng=rng),
        name=name or "Learner",
        llm_config=llm_config,
    )


__all__ = [
    "MSLQ",
    "MSLQConstruct",
    "ConstructStats",
    "ItemStats",
    "latent",
    "sample",
    "encode",
    "decode",
    "where",
    "Condition",
    "conditional_mask",
    "select_top_k",
    "construct_names",
    "learner_from_latent",
    "sample_learner",
    "generate_learner_characteristics",
    "generate_responses",
    "INSTRUMENT_ITEM_TEMPLATE",
    "INSTRUMENT_PREAMBLE",
    "instrument_characteristics",
    "instrument_item_ratings",
]
