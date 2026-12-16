"""Policy divergences: value functions and, where differentiable, their gradients in the second argument."""

from .kl import kl_divergence, kl_divergence_gradient, reverse_kl_divergence, reverse_kl_divergence_gradient
from .jeffreys import jeffreys_divergence, jeffreys_divergence_gradient
from .js import js_divergence, js_divergence_gradient
from .h2 import hellinger_squared_distance, hellinger_squared_distance_gradient
from .tvd import total_variation_distance
from .smoothing import normalize

__all__ = [
    "kl_divergence", "kl_divergence_gradient",
    "reverse_kl_divergence", "reverse_kl_divergence_gradient",
    "jeffreys_divergence", "jeffreys_divergence_gradient",
    "js_divergence", "js_divergence_gradient",
    "hellinger_squared_distance", "hellinger_squared_distance_gradient",
    "total_variation_distance",
    "normalize",
]
