"""Learning Context Vault (LCV).

Toolkit for building learner contexts and measuring how LLMs personalize
instructional strategy selection.

Pipeline::

    sample (profiles.mslq) → LearningContext → estimate_policies
        → compare_policies
"""

from __future__ import annotations

__version__ = "0.3.0.dev0"

from .compare import compare_policies
from .context import Characteristic, GroupLearningContext, Learner, LearningContext
from .data.loaders import load_instructional_strategies, load_learning_objectives
from .estimate import CountTensor, PolicyTensor, estimate_ablation, estimate_policies
from .examples import EXAMPLE_NAMES, Example, load_example
from .llm import LLM, Claude, Gemini, GPT, LLMConfig, llm_factory

__all__ = [
    "__version__",
    "Learner",
    "LearningContext",
    "GroupLearningContext",
    "Characteristic",
    "CountTensor",
    "PolicyTensor",
    "estimate_policies",
    "estimate_ablation",
    "compare_policies",
    "load_example",
    "Example",
    "EXAMPLE_NAMES",
    "load_instructional_strategies",
    "load_learning_objectives",
    "LLM",
    "LLMConfig",
    "GPT",
    "Gemini",
    "Claude",
    "llm_factory",
]
