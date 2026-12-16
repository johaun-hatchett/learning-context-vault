from __future__ import annotations

"""MSLQ qualitative characteristic synthesis (LLM rephrasing of item ratings)."""

from multiprocessing.pool import ThreadPool
from typing import List, Optional

import numpy as np
import pandas as pd

from ...context.characteristics import Characteristic
from ...llm import LLMConfig, llm_factory
from .data import MSLQ
from .latent import Array, decode


SYNTHESIS_INSTRUCTIONS = """
You are a helpful assistant.

Using the learner's rating of the given item prompt, rephrase the prompt into a qualitative observation that describes the learner. Recall that the Likert-7 scale ranges from 1 (not true of me at all) to 7 (very true of me).

Your output must only consist of the observation; do not generate any other text.
Map the rating to an appropriate intensity faithfully — do not add reasons, explanations, or inferences beyond what the rating itself conveys.
"""

SYNTHESIS_EXAMPLES = [
    {"role": "user", "content": "The learner rated the MSLQ item 'I prefer course material that really challenges me so I can learn new things.' as 7."},
    {"role": "assistant", "content": "The learner strongly prefers course material that challenges them to learn new things."},
    {"role": "user", "content": "The learner rated the MSLQ item 'I have an uneasy, upset feeling when I take an exam.' as 1."},
    {"role": "assistant", "content": "The learner never experiences uneasy, upset feelings when taking exams."},
    {"role": "user", "content": "The learner rated the MSLQ item 'I ask another student in this class for help when I cannot understand the material.' as 4."},
    {"role": "assistant", "content": "The learner sometimes asks another student in the class for help when they cannot understand the material."},
]


def generate_responses(z: Array) -> pd.DataFrame:
    """Generate MSLQ responses corresponding to the given latent vector."""
    mslq = MSLQ()
    generated_scores = []
    for score, (construct, items) in zip(decode(z), mslq.items.by_construct()):
        for item in items:
            text = item.text
            loading = item.factor_loading
            stats = mslq.constructs.get(construct)
            std = stats.std
            noise = std * np.sqrt(1 - loading**2)
            item_score = int(np.clip(np.random.normal(score, noise), 1, 7).round())
            if item.reverse_scored:
                item_score = 8 - item_score
            generated_scores.append({
                "number": item.number,
                "text": text,
                "score": item_score,
                "construct": construct,
                "loading": loading,
            })
    return pd.DataFrame(generated_scores)


INSTRUMENT_PREAMBLE = (
    "On a questionnaire rated from 1 (not at all true of me) to 7 (very true of me), "
    "the learner gave these ratings:"
)
INSTRUMENT_ITEM_TEMPLATE = '"{text}" {rating}.'


def instrument_item_ratings(z: Array, rng: Optional[np.random.Generator] = None) -> pd.DataFrame:
    """One MSLQ item rating per construct, as the learner would answer it.

    For each construct, the highest-loading item gets a rating on the construct's
    1-7 scale: by default the learner's construct score itself (rounded and clipped),
    so the rating exactly reflects the profile. With ``rng``, the rating is instead
    drawn from a one-factor measurement model: with standardized construct score
    ``y_c`` and loading ``lam``, the standardized item response is
    ``lam * y_c + sqrt(1 - lam**2) * eps`` (``eps ~ N(0, 1)``). Reverse-scored items
    are flipped (``8 - r``) to the rating the learner would circle.
    """
    mslq = MSLQ()
    y = np.asarray(z, dtype=float) @ np.linalg.cholesky(mslq.constructs.correlations).T
    eps = rng.standard_normal(len(y)) if rng is not None else None
    rows = []
    for k, (construct, items) in enumerate(mslq.items.by_construct()):
        item = max(items, key=lambda it: it.factor_loading)
        lam = item.factor_loading
        stats = mslq.constructs.get(construct)
        item_std = y[k] if eps is None else lam * y[k] + np.sqrt(1.0 - lam**2) * eps[k]
        rating = int(np.clip(np.round(stats.mean + stats.std * item_std), 1, 7))
        shown = 8 - rating if item.reverse_scored else rating
        rows.append({
            "construct": construct,
            "item_number": item.number,
            "item_text": item.text,
            "factor_loading": lam,
            "reverse_scored": item.reverse_scored,
            "construct_direction_rating": rating,
            "rating": shown,
        })
    return pd.DataFrame(rows)


def instrument_characteristics(
    z: Array, rng: Optional[np.random.Generator] = None
) -> tuple[List[Characteristic], pd.DataFrame]:
    """Characteristics that quote the MSLQ item and the learner's rating verbatim (no LLM rephrasing).

    Use with ``INSTRUMENT_PREAMBLE`` as the context preamble, which states the rating scale once.
    """
    ratings = instrument_item_ratings(z, rng)
    characteristics = [
        Characteristic(row.construct, INSTRUMENT_ITEM_TEMPLATE.format(text=row.item_text, rating=row.rating))
        for row in ratings.itertuples()
    ]
    return characteristics, ratings


def generate_learner_characteristics(
    z: Array, *, llm_config: Optional[LLMConfig] = None
) -> List[Characteristic]:
    """Generate qualitative learner characteristics for a latent vector."""
    prompts = []
    template = "The learner rated the statement {text!r} a {score}/7 on the MSLQ (factor loading: {loading:.2f})."
    for construct, group in generate_responses(z).groupby("construct", sort=False):
        evidence = group.sort_values(by="loading", ascending=False).head(1)
        prompts.append({
            "construct": construct,
            "prompt": " ".join(template.format_map(row) for _, row in evidence.iterrows()),
        })

    if llm_config is not None:
        llm_config.instructions = SYNTHESIS_INSTRUCTIONS
        llm = llm_factory(llm_config)
        synthesize_prompt = lambda x: llm.run(x["prompt"], history=SYNTHESIS_EXAMPLES)
        with ThreadPool() as pool:
            observations = list(pool.map(synthesize_prompt, prompts))
        return [
            Characteristic(p["construct"], observation)
            for p, observation in zip(prompts, observations)
        ]
    return [Characteristic(p["construct"], p["prompt"]) for p in prompts]
