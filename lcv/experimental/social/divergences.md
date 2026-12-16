# Divergences as bargaining utilities

Moved from the docstrings in `lcv/divergences/`.

## `__init__.py`

Policy divergences. Each divergence usable as a bargaining utility is a plain value function
plus a plain gradient function (`X_gradient(p, q) = d(-X(p, q)) / dq`) -- paired only where
pairing actually matters, in `lcv/experimental/social/game.py::UTILITY_KERNELS`. `total_variation_distance`
has no gradient sibling: it's not usable as a bargaining utility (see `tvd.py`), only as a
comparison metric.

## `tvd.py`

Total variation distance.

Not usable as a bargaining utility (see `lcv/experimental/social/game.py`) -- it's
piecewise-linear, so its weighted-utilitarian optimum has no smooth stationarity condition
and behaves like a weighted median rather than a clean mixture, and nesting a non-smooth
sub-solve inside `frontier_policy`'s root-finding would be numerically fragile. Kept here as a
plain comparison metric (e.g. for loss/GOF computations), not a `Divergence`, since it has no
role that requires a gradient.

## `h2.py`

Squared Hellinger distance.

Has a closed-form frontier point (see `lcv/experimental/social/frontier.py::frontier_policy`): expanding
(sqrt(p_i,a) - sqrt(pi_a))^2 and dropping the terms that are constant or linear in pi (the linear
term integrates to a constant against the simplex constraint) reduces the weighted-utilitarian
problem to maximizing a linear functional of sqrt(pi) on the L2 sphere, which is solved by
aligning with that functional directly: pi* is proportional to (coords @ sqrt(marginals))^2.

## `kl.py`

KL divergence and its reverse-argument variant.

Both have closed-form frontier points (see `lcv/experimental/social/frontier.py::frontier_policy`):
KL's weighted-utilitarian optimum is the arithmetic mixture `coords @ marginals`; reverse-KL's
is the normalized weighted geometric mixture `softmax(coords @ log(marginals))` (its objective
is a negative-entropy-regularized linear functional, which always maximizes to a softmax).
