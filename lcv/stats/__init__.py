"""Statistical helpers (bootstrap, jackknife, saturation)."""

from .bootstrap import bootstrap_node_indices, bootstrap_node_statistic
from .saturation import distribution_distance, saturation_from_counts
from .stats import (
    Alternative,
    ConfidenceInterval,
    EdgeSpec,
    JackknifeEstimate,
    JackknifeTTestResult,
    jackknife_correlation,
    jackknife_mean,
)

__all__ = [
    "Alternative",
    "ConfidenceInterval",
    "EdgeSpec",
    "JackknifeEstimate",
    "JackknifeTTestResult",
    "jackknife_correlation",
    "jackknife_mean",
    "bootstrap_node_indices",
    "bootstrap_node_statistic",
    "distribution_distance",
    "saturation_from_counts",
]
