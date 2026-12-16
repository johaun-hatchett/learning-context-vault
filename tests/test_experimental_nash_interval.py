"""Regressions for Nash searches whose equal-blend start is not feasible."""
import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from lcv.experimental.social.frontier import nash
from lcv.experimental.social.game import make_game


@pytest.mark.parametrize("reverse", [False, True])
def test_nash_finds_positive_gains_from_infeasible_equal_blend(reverse):
    individuals = np.array([[.7, .2, .1], [.2, .7, .1]])
    if reverse:
        individuals = individuals[::-1]
    game = make_game(individuals, np.array([.65, .15, .2]))
    assert game.gains(individuals.mean(0)).min() < 0
    result = nash(game)
    assert np.all(game.gains(result) > 0)
    # Independent dense search establishes the global region, then refines it.
    grid = np.linspace(0, 1, 10001)
    policies = grid[:, None] * individuals[0] + (1-grid[:, None]) * individuals[1]
    gains = np.array([game.gains(p) for p in policies])
    feasible = np.all(gains > 0, axis=1)
    score = np.full(len(grid), -np.inf)
    score[feasible] = np.log(gains[feasible]).sum(1)
    j = score.argmax()
    optimum = minimize_scalar(
        lambda w: -np.log(game.gains(w*individuals[0] + (1-w)*individuals[1])).sum(),
        bounds=(grid[j-1], grid[j+1]), method="bounded",
        options={"xatol": 1e-13},
    )
    expected = optimum.x*individuals[0] + (1-optimum.x)*individuals[1]
    np.testing.assert_allclose(result, expected, atol=1e-7)


def test_nash_rejects_baseline_on_pareto_frontier():
    individuals = np.array([[.7, .2, .1], [.2, .7, .1]])
    # A frontier baseline cannot be strictly improved for both learners.
    game = make_game(individuals, individuals[0])
    with pytest.raises(ValueError, match="positive gains"):
        nash(game)


def test_nash_is_invariant_to_learner_relabeling():
    individuals = np.array([[.7, .2, .1], [.2, .7, .1]])
    baseline = np.array([.65, .15, .2])
    a = nash(make_game(individuals, baseline, weights=np.array([.3, .7])))
    b = nash(make_game(individuals[::-1], baseline, weights=np.array([.7, .3])))
    np.testing.assert_allclose(a, b, atol=1e-7)


def test_batch_solver_does_not_reuse_pre_fix_nash_cache(tmp_path):
    from lcv.experimental.social.solver import compute_bargaining_result

    individuals = np.array([[.7, .2, .1], [.2, .7, .1]])
    baseline = np.array([.65, .15, .2])
    group = np.broadcast_to(individuals.mean(0), (2, 2, 3)).copy()
    observed = np.array([[False, True], [False, False]])
    stale = np.broadcast_to(baseline, group.shape).copy()
    np.save(tmp_path / "solutions-nash.npy", stale)
    result = compute_bargaining_result(
        "nash", baseline, individuals, group, output_dir=str(tmp_path), observed=observed,
    )
    assert np.all(make_game(individuals, baseline).gains(result.solutions[0, 1]) > 0)
    assert (tmp_path / "solutions-nash-ir-interval-v2.npy").exists()
    np.testing.assert_array_equal(np.load(tmp_path / "solutions-nash.npy"), stale)
