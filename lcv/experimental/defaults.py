"""Trial settings and divergences the studies have in common."""

from lcv.divergences import js_divergence, kl_divergence

DIVERGENCES = {"kl": kl_divergence, "js": js_divergence}
DIVERGENCE_LABELS = {"kl": "KL", "js": "JS"}

N_TRIALS = 50
N_SELECTED_STRATEGIES = 5
