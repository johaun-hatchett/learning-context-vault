"""Social-choice / compromise models of instructional policy aggregation across learners."""

from .efficiency import radial_efficiency
from .game import BargainingGame, make_game
from .social import (
    CompromiseResult,
    CompromiseSummary,
    DEFAULT_METHODS,
    compromise_policies,
    evaluate_compromise_fit,
    fit_compromise_weights,
    make_compromise_solver,
)
from .solver import BargainingSolver, BargainingResult, compute_bargaining_result

__all__ = [
    "BargainingGame",
    "BargainingResult",
    "BargainingSolver",
    "CompromiseResult",
    "CompromiseSummary",
    "DEFAULT_METHODS",
    "compromise_policies",
    "compute_bargaining_result",
    "evaluate_compromise_fit",
    "fit_compromise_weights",
    "make_compromise_solver",
    "make_game",
    "radial_efficiency",
]
