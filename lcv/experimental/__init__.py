"""Code shared by studies whose papers are not submitted yet. The API may change without notice.

Modules move into the main package once the papers that use them are locked in.

- ``ranking``: Plackett-Luce model for rankings with ties
- ``collect``: cached, resumable model calls with validated replies
- ``social``: multi-learner compromise and social-choice rules (needs ``cvxpy``)
- ``defaults``: trial settings and divergences the studies have in common
- ``workspace``: finds the folder that holds ``studies/`` and puts it on ``sys.path``

Import the module you need, e.g. ``from lcv.experimental import ranking``.
"""
