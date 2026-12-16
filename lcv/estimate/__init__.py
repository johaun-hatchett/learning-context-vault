"""Estimate instructional policies from learning contexts."""

from .estimate import (
    downsample_policy_run,
    estimate_ablation,
    estimate_policies,
    trial_subset_indices,
)
from .tensor import CountTensor, PolicyTensor, all_observed, normalize
from .trials import (
    TrialConfig,
    instructional_design_prompt,
    parse_ranked_strategies,
    run_trials,
    write_run_metadata,
)
from .watch import collect_snapshot, find_free_port, serve as serve_watch, start_watch

__all__ = [
    "CountTensor",
    "PolicyTensor",
    "all_observed",
    "normalize",
    "TrialConfig",
    "run_trials",
    "parse_ranked_strategies",
    "instructional_design_prompt",
    "estimate_policies",
    "estimate_ablation",
    "downsample_policy_run",
    "trial_subset_indices",
    "write_run_metadata",
    "collect_snapshot",
    "serve_watch",
    "start_watch",
    "find_free_port",
]
