from __future__ import annotations

"""Core classes for learners and learning contexts (profile-agnostic)."""

import random
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .characteristics import Characteristic


@dataclass
class Learner:
    """A learner: identity + embedding + full, unfiltered characteristic set.

    Profile suites (e.g. ``lcv.profiles.mslq``) build instances; this type stays
    free of suite-specific sampling / synthesis logic.
    """

    name: str
    embedding: np.ndarray
    characteristics: List[Characteristic]

    def __post_init__(self):
        self.embedding = np.asarray(self.embedding)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "Learner":
        return cls(
            name=data["name"],
            embedding=data["embedding"],
            characteristics=[Characteristic(**c) for c in data["characteristics"]],
        )

    def to_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "embedding": self.embedding.tolist(),
            "characteristics": [c._asdict() for c in self.characteristics],
        }


@dataclass
class LearningContext:
    """Learner characteristics plus a learning objective."""

    characteristics: List[Characteristic]
    objective: str
    preamble: str = ""  # optional text shown once before the characteristics (e.g. a rating scale)

    @classmethod
    def from_learner(
        cls,
        learner: Learner,
        objective: str,
        *,
        select: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        construct_order: Optional[Sequence[str]] = None,
        preamble: str = "",
    ) -> "LearningContext":
        """Build a context from a ``Learner``, optionally selecting characteristics.

        ``select(embedding)`` returns a boolean mask. Pass ``construct_order`` when the
        mask is aligned to a named construct axis (e.g. ``MSLQ().constructs.names``);
        otherwise the mask must match ``learner.characteristics`` order.
        """
        if select is None:
            characteristics = list(learner.characteristics)
        else:
            mask = np.asarray(select(learner.embedding), dtype=bool)
            if construct_order is None:
                construct_order = [c.construct for c in learner.characteristics]
                if len(mask) != len(construct_order):
                    raise ValueError(
                        f"select mask length {len(mask)} != n characteristics "
                        f"{len(construct_order)}; pass construct_order= explicitly "
                        "(e.g. MSLQ().constructs.names)"
                    )
            keep = {name for name, k in zip(construct_order, mask) if k}
            characteristics = [c for c in learner.characteristics if c.construct in keep]
        return cls(characteristics, objective, preamble)

    def shuffle(self) -> "LearningContext":
        """Return a new LearningContext with characteristics in a random order."""
        shuffled = list(self.characteristics)
        random.shuffle(shuffled)
        return LearningContext(shuffled, self.objective, self.preamble)

    def describe(self) -> str:
        """Preamble (if any) followed by the characteristic observations."""
        return " ".join(([self.preamble] if self.preamble else []) + [c.observation for c in self.characteristics])

    def to_prompt(self) -> str:
        return " ".join([self.describe(), self.objective])

    def to_dict(self) -> Dict[str, object]:
        out: Dict[str, object] = {
            "characteristics": [c._asdict() for c in self.characteristics],
            "objective": self.objective,
        }
        if self.preamble:
            out["preamble"] = self.preamble
        return out


_OBJECTIVE_VERB_RE = re.compile(r"^The learner (\w+?)s\b")
_OBJECTIVE_VERB_RE_PLURAL = re.compile(r"^The learner\(s\) (\w+)\b")


def pluralize_objective(objective: str) -> str:
    """Rewrite a single-learner objective into its group form."""
    match = _OBJECTIVE_VERB_RE.match(objective)
    if not match:
        raise ValueError(
            f"Objective doesn't match the expected 'The learner <verb>s ...' template: {objective!r}"
        )
    verb = match.group(1)
    return _OBJECTIVE_VERB_RE.sub(f"The learner(s) {verb}", objective, count=1)


def singularize_objective(objective: str) -> str:
    """Rewrite a group objective into its single-learner form."""
    match = _OBJECTIVE_VERB_RE_PLURAL.match(objective)
    if not match:
        raise ValueError(
            f"Objective doesn't match the expected 'The learner(s) <verb> ...' template: {objective!r}"
        )
    verb = match.group(1)
    return _OBJECTIVE_VERB_RE_PLURAL.sub(f"The learner {verb}s", objective, count=1)


class GroupLearningContext:
    """A container over an arbitrary group of ``LearningContext``s, with an optional group-level objective."""

    def __init__(self, *contexts: LearningContext, objective: Optional[str] = None):
        self.contexts: Tuple[LearningContext, ...] = contexts
        self.objective = objective

    @classmethod
    def from_learners(
        cls,
        learners: List[Learner],
        objective: str,
        *,
        select: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        construct_order: Optional[Sequence[str]] = None,
    ) -> "GroupLearningContext":
        """``objective`` is the group-level form; each individual context gets the singularized form."""
        singular = singularize_objective(objective)
        contexts = [
            LearningContext.from_learner(
                learner, singular, select=select, construct_order=construct_order
            )
            for learner in learners
        ]
        return cls(*contexts, objective=objective)

    def to_dict(self) -> Dict[str, object]:
        n_learners = len(self.contexts)
        padding = len(str(n_learners))
        return {
            "learners": {
                f"learner{i + 1:0{padding}d}": [c._asdict() for c in context.characteristics]
                for i, context in enumerate(self.contexts)
            },
            "objective": self.objective,
        }

    def to_prompt(self) -> str:
        objective = self.objective
        header = f"{objective}\n\n" if objective is not None else ""
        learner_blocks = "".join(
            f"LEARNER {i + 1}: {context.describe()}\n\n"
            for i, context in enumerate(self.contexts)
        )
        return f"{header}{learner_blocks}".rstrip() + "\n"
