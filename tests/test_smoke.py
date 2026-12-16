"""Smoke tests for the Learning Context Vault public surface (no API keys)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import lcv
from lcv import (
    Characteristic,
    CountTensor,
    LearningContext,
    PolicyTensor,
    compare_policies,
    estimate_policies,
)
from lcv.data import load_instructional_strategies, load_learning_objectives
from lcv.divergences import kl_divergence, total_variation_distance
from lcv.estimate import trials as trials_mod
from lcv.llm import LLMConfig
from lcv.examples import load_context, load_example, load_learner, load_objective
from lcv.profiles import mslq
from lcv.profiles.mslq import MSLQ


def test_version():
    assert lcv.__version__ == "0.3.0.dev0"


def test_assets_load():
    strategies = load_instructional_strategies()
    objectives = load_learning_objectives()
    assert isinstance(strategies, list) and len(strategies) > 0
    assert isinstance(objectives, list) and len(objectives) > 0
    assert len(MSLQ().constructs.names) == 15


def test_mslq_roundtrip():
    z = mslq.sample(4, method="iid", rng=np.random.default_rng(0))
    assert z.shape == (4, 15)
    y = mslq.decode(z[0])
    assert y.shape == (15,)
    z2 = mslq.encode(y)
    np.testing.assert_allclose(z2, z[0], rtol=1e-5, atol=1e-5)


def test_mslq_where_conditions():
    pool = mslq.sample(64, method="iid", rng=np.random.default_rng(1))
    a = mslq.where("test_anxiety <= 0.9")
    b = mslq.where("self_efficacy >= 0.1")
    c = mslq.where("task_value <= 0.05")
    keep = (a | b) & ~c

    mask = keep.mask(pool)
    assert mask.dtype == bool and mask.shape == (64,)
    sample = keep(pool)
    assert sample.ndim == 2 and sample.shape[1] == 15
    assert sample.shape[0] == int(mask.sum())
    np.testing.assert_array_equal(sample, pool[mask])

    expr = "test_anxiety <= 0.9"
    np.testing.assert_array_equal(mslq.conditional_mask(pool, expr), mslq.where(expr).mask(pool))


def test_divergences():
    p = np.array([0.5, 0.5])
    q = np.array([0.9, 0.1])
    assert kl_divergence(p, q) >= 0
    assert 0 <= total_variation_distance(p, q) <= 1


def test_count_policy_tensors():
    support = np.array(["a", "b", "c"])
    counts = np.arange(12, dtype=float).reshape(2, 2, 3)
    from lcv import CountTensor
    from lcv.estimate.tensor import all_observed

    tensor = CountTensor(counts=counts, support=support, observed=all_observed((2, 2)))
    assert tensor.shape == (2, 2, 3)
    np.testing.assert_array_equal(tensor[0, 1], counts[0, 1])
    assert isinstance(tensor[0], CountTensor)
    probs = tensor.normalize()
    assert isinstance(probs, PolicyTensor)
    np.testing.assert_allclose(np.asarray(probs).sum(axis=-1), 1.0)
    smoothed = tensor.normalize(pseudocount=0.5)
    np.testing.assert_allclose(np.asarray(smoothed).sum(axis=-1), 1.0)
    assert not np.allclose(np.asarray(probs), np.asarray(smoothed))
    np.testing.assert_array_equal(np.asarray(tensor), counts)

    items = list(tensor.items())
    assert len(items) == 4
    (i, j), vec = items[0]
    assert isinstance(i, int) and isinstance(j, int)
    assert vec.shape == (3,)


def test_learning_context_prompt():
    learner = load_learner()
    objective = load_objective()
    context = load_context(k=5)
    assert learner.name
    assert objective
    assert context.to_prompt()
    assert len(context.characteristics) == 5


def test_load_example_packs():
    lc = load_example("learner-context")
    assert set(lc) >= {"learner", "context", "objective", "meta"}
    assert lc["context"].to_prompt()
    assert lc.name == "learner-context"
    assert "Learner" in repr(lc) and "description:" in repr(lc)

    di = load_example("differentiated-instruction")
    assert len(di["contexts"]) == 50
    assert di["baseline"].shape == (22,)
    assert di["targeted"].shape == (50, 22)
    summary = compare_policies(di["baseline"], di["targeted"], pseudocount=0.5)
    assert "kl" in summary
    assert "CountTensor" in repr(di)

    ca = load_example("characteristic-ablation")
    assert ca["baseline"].shape[-1] == 22
    assert len(ca["ablations"]) >= 15
    assert ca["context"].objective

    try:
        load_example("not-a-real-example")
        assert False, "expected ValueError"
    except ValueError:
        pass


class _FakeLLM:
    def __init__(self, config):
        self.config = config
        self.model = getattr(config, "model", "fake")
        self.last_usage = None
        self._i = 0

    def run(self, prompt: str) -> str:
        strategies = load_instructional_strategies()
        start = self._i % len(strategies)
        self._i += 1
        picks = [strategies[(start + j) % len(strategies)] for j in range(5)]
        self.last_usage = {
            "total_tokens": 100 + self._i,
            "prompt_tokens": 80,
            "completion_tokens": 20 + self._i,
        }
        return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(picks))


def test_estimate_policies_shapes(monkeypatch, tmp_path):
    monkeypatch.setattr(trials_mod, "llm_factory", lambda cfg: _FakeLLM(cfg))

    objective = "The learner wants to practice integration by parts."
    contexts = [
        LearningContext(
            characteristics=[Characteristic("test_anxiety", f"obs-{i}")],
            objective=objective,
        )
        for i in range(3)
    ]
    llm = LLMConfig(model="fake")
    n_s = len(load_instructional_strategies())

    baseline, targeted = estimate_policies(contexts, llm, n_trials=4, n_selected=5, group_size=1)
    assert baseline is not None
    assert isinstance(baseline, CountTensor)
    assert baseline.shape == (n_s,)
    assert targeted.shape == (3, n_s)
    assert baseline.observed.shape == ()
    assert targeted.observed.shape == (3,)
    assert bool(baseline.observed) and targeted.observed.all()

    none_base, targeted2 = estimate_policies(
        contexts, llm, n_trials=2, estimate_baseline=False, group_size=1
    )
    assert none_base is None
    assert targeted2.shape[0] == 3

    baseline3, joint = estimate_policies(contexts, llm, n_trials=2, group_size=2)
    assert baseline3 is not None
    assert joint.shape == (3, 3, n_s)
    assert joint.observed.all()

    with pytest.raises(ValueError, match="pseudocount requires normalize"):
        estimate_policies(contexts, llm, n_trials=1, pseudocount=0.5, normalize=False)

    base_p, targ_p = estimate_policies(
        contexts, llm, n_trials=2, group_size=1, normalize=True, pseudocount=0.5
    )
    assert isinstance(base_p, PolicyTensor) and isinstance(targ_p, PolicyTensor)
    np.testing.assert_allclose(np.asarray(base_p).sum(), 1.0, atol=1e-6)

    # degree-bounded incomplete pairs
    contexts4 = contexts + [
        LearningContext(
            characteristics=[Characteristic("test_anxiety", "obs-3")],
            objective=objective,
        )
    ]
    _, pairs = estimate_policies(
        contexts4, llm, n_trials=1, group_size=2, mode="degree", degree=2, rng=0
    )
    assert pairs.shape == (4, 4, n_s)
    assert int(pairs.observed.sum()) == 4 * 2  # n * degree ordered pairs
    assert not pairs.observed.diagonal().any()
    np.testing.assert_array_equal(pairs.observed, pairs.observed.T)
    assert len(list(pairs.items())) == 8

    _, pairs7 = estimate_policies(
        contexts4, llm, n_trials=1, group_size=2, mode="2-reg", rng=1
    )
    assert int(pairs7.observed.sum()) == 4 * 2

    summary = compare_policies(baseline, targeted)
    assert "kl" in summary and "tvd" in summary

    out = tmp_path / "run"
    estimate_policies(contexts[:1], llm, n_trials=3, n_selected=5, group_size=1, output_dir=out)
    meta_path = out / "run_metadata.json"
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text())
    assert meta["model"] == "fake"
    assert meta["n_trials"] == 3
    assert meta["totals"]["n_groups"] >= 1
    assert meta["totals"]["total_tokens"] is not None
    assert meta["totals"]["total_tokens"] > 0
    cached = np.load(out / "targeted.npz")
    assert "observed" in cached.files

    trial_path = out / "tmp" / "baseline-trials" / "trial-000.json"
    assert trial_path.exists()
    trial = json.loads(trial_path.read_text())
    assert isinstance(trial, dict)
    assert "strategies" in trial and "usage" in trial
    assert trial["usage"]["total_tokens"] > 0
    assert "latency_s" in trial

    # Legacy list-only caches still reload.
    legacy = out / "tmp" / "baseline-trials" / "trial-001.json"
    legacy.write_text(json.dumps(trial["strategies"]))
    estimate_policies(
        contexts[:1], llm, n_trials=3, n_selected=5, group_size=1, output_dir=out, overwrite=False
    )
    assert (out / "run_metadata.json").exists()

    # Resume merge: offdiag after a degree run only fills missing cells.
    out2 = tmp_path / "pairs"
    estimate_policies(
        contexts4, llm, n_trials=1, group_size=2, mode="degree", degree=2, rng=1, output_dir=out2
    )
    first = np.load(out2 / "targeted.npz")
    n_first = int(np.asarray(first["observed"]).sum())
    estimate_policies(
        contexts4,
        llm,
        n_trials=1,
        group_size=2,
        mode="offdiag",
        output_dir=out2,
        overwrite=False,
    )
    second = np.load(out2 / "targeted.npz")
    assert int(np.asarray(second["observed"]).sum()) == 4 * 3  # all offdiag
    assert int(np.asarray(second["observed"]).sum()) > n_first

    # Downsample aggregates to a prefix of trials; JSON caches stay intact.
    from lcv.estimate import downsample_policy_run

    before = np.load(out / "targeted.npz")["counts"].sum()
    info = downsample_policy_run(out, n_trials=2, mode="prefix", n_selected=5)
    assert list(info["indices"]) == [0, 1]
    after = np.load(out / "targeted.npz")["counts"]
    assert after.sum() == 2 * 5  # n_trials * n_selected
    assert before == 3 * 5
    assert len(list((out / "tmp" / "baseline-trials").glob("trial-*.json"))) == 3
    meta2 = json.loads((out / "run_metadata.json").read_text())
    assert meta2["n_trials"] == 2
    assert meta2["downsample"]["mode"] == "prefix"
