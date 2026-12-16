"""Study-level policy estimation (baseline + targeted)."""

from __future__ import annotations

import itertools
import json
import logging
import re
import time
from pathlib import Path
from typing import Any, List, Literal, Optional, Sequence, Union

import numpy as np
from tqdm.auto import trange

from ..context.core import GroupLearningContext, LearningContext, pluralize_objective
from ..data.loaders import load_instructional_strategies
from ..llm import LLMConfig
from .tensor import CountTensor, PolicyTensor, all_observed
from .trials import (
    TrialConfig,
    load_trial_cache_record,
    run_trials,
    usage_logger,
    write_run_metadata,
)

GroupMode = str  # "full" | "offdiag" | "degree" | "7-reg" | "k-reg" …
TensorOut = Union[CountTensor, PolicyTensor]
DownsampleMode = Literal["prefix", "random"]

_TARGETED_STEM_RE = re.compile(r"^targeted-((?:\d+)(?:-\d+)*)$")
_REG_MODE_RE = re.compile(r"^(\d+)\s*-?\s*reg(?:ular)?$", re.IGNORECASE)


def _make_logger(name: str) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.propagate = False
    return log


_LOG_FORMAT = logging.Formatter(
    "%(asctime)s %(levelname)-5s %(name)-8s %(message)s", datefmt="%H:%M:%S"
)


def _attach_file_handler(log: logging.Logger, path: Path) -> None:
    for h in list(log.handlers):
        if isinstance(h, logging.FileHandler):
            log.removeHandler(h)
            h.close()
    handler = logging.FileHandler(path)
    handler.setFormatter(_LOG_FORMAT)
    log.addHandler(handler)


progress_logger = _make_logger("lcv.estimate.progress")
ContextLike = Union[LearningContext, GroupLearningContext]


def _normalize_mode(mode: str, degree: int | None) -> tuple[str, int | None]:
    """Map ``mode`` to ``(canonical, degree)``. Accepts ``\"7-reg\"`` / ``\"7-regular\"``."""
    m = str(mode).strip()
    if m in ("full", "offdiag", "degree"):
        return m, degree
    match = _REG_MODE_RE.fullmatch(m)
    if match:
        k = int(match.group(1))
        if degree is not None and int(degree) != k:
            raise ValueError(f"mode={mode!r} conflicts with degree={degree}")
        return "degree", k
    raise ValueError(
        f"unknown mode {mode!r}; expected 'full', 'offdiag', 'degree', or 'k-reg' (e.g. '7-reg')"
    )


def _as_rng(rng: np.random.Generator | int | None) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def _random_regular_edges(
    n: int, degree: int, rng: np.random.Generator, *, max_tries: int = 2000
) -> list[tuple[int, int]]:
    """Sample a simple degree-regular undirected graph; return sorted undirected edges."""
    if degree < 1 or degree >= n:
        raise ValueError(f"degree must satisfy 0 < degree < n, got degree={degree}, n={n}")
    if (n * degree) % 2 != 0:
        raise ValueError(f"n * degree must be even for a regular graph (n={n}, degree={degree})")

    target = n * degree // 2
    for _ in range(max_tries):
        stubs = np.repeat(np.arange(n), degree)
        rng.shuffle(stubs)
        edges: set[tuple[int, int]] = set()
        ok = True
        for a, b in zip(stubs[0::2], stubs[1::2]):
            if a == b:
                ok = False
                break
            edge = (int(a), int(b)) if a < b else (int(b), int(a))
            if edge in edges:
                ok = False
                break
            edges.add(edge)
        if ok and len(edges) == target:
            return sorted(edges)
    raise RuntimeError(
        f"failed to sample a {degree}-regular graph on {n} nodes after {max_tries} tries"
    )


def _resolve_group_indices(
    n: int,
    group_size: int,
    *,
    mode: GroupMode,
    degree: int | None,
    rng: np.random.Generator | int | None,
) -> list[tuple[int, ...]]:
    mode, degree = _normalize_mode(mode, degree)
    if mode == "full":
        return list(itertools.product(range(n), repeat=group_size))

    if mode == "offdiag":
        return [
            idx
            for idx in itertools.product(range(n), repeat=group_size)
            if len(set(idx)) == group_size
        ]

    if mode == "degree":
        if group_size != 2:
            raise ValueError('mode="degree" / "k-reg" requires group_size=2')
        if degree is None:
            raise ValueError('mode="degree" requires degree=... (or use mode="7-reg")')
        edges = _random_regular_edges(n, degree, _as_rng(rng))
        ordered: list[tuple[int, ...]] = []
        for i, j in edges:
            ordered.append((i, j))
            ordered.append((j, i))
        return ordered

    raise ValueError(f"unknown mode {mode!r}; expected 'full', 'offdiag', or 'degree'")


def _cache_stem(index: tuple[int, ...]) -> str:
    return "targeted-" + "-".join(f"{i:02d}" for i in index)


def _policy_from_ranked(
    ranked: List[List[str]],
    support: Sequence[str],
    *,
    n_selected: int,
) -> CountTensor:
    return CountTensor.from_ranked(ranked, support, n_selected=n_selected)


def _save_counts(path: Path, policy: CountTensor) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        counts=policy.counts,
        support=policy.support,
        observed=policy.observed,
    )


def _load_counts(path: Path) -> CountTensor:
    data = np.load(path, allow_pickle=True)
    counts = np.asarray(data["counts"])
    support = np.asarray(data["support"])
    if "observed" in data.files:
        observed = np.asarray(data["observed"])
    else:
        observed = all_observed(counts.shape[:-1])
    return CountTensor(counts=counts, support=support, observed=observed)


# Public aliases used by study loaders
_save_policy = _save_counts
_load_policy = _load_counts


def trial_subset_indices(
    n_available: int,
    n_trials: int,
    *,
    mode: DownsampleMode = "prefix",
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    """Choose ``n_trials`` indices from ``0 .. n_available-1`` (matched across cells).

    ``prefix`` keeps ``0 .. n_trials-1`` — the same subset ``run_trials(n_trials=…)``
    would load from cache. ``random`` draws without replacement (sorted).
    """
    if n_available < 1:
        raise ValueError(f"n_available must be >= 1, got {n_available}")
    if n_trials < 1:
        raise ValueError(f"n_trials must be >= 1, got {n_trials}")
    if n_trials > n_available:
        raise ValueError(f"n_trials={n_trials} > n_available={n_available}")
    if mode == "prefix":
        return np.arange(n_trials, dtype=int)
    if mode == "random":
        gen = np.random.default_rng(rng)
        return np.sort(gen.choice(n_available, size=n_trials, replace=False).astype(int))
    raise ValueError(f"unknown mode {mode!r}; expected 'prefix' or 'random'")


def _ranked_from_trial_dir(trial_dir: Path, indices: Sequence[int]) -> list[list[str]]:
    ranked: list[list[str]] = []
    for t in indices:
        path = Path(trial_dir) / f"trial-{int(t):03d}.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing trial cache {path}")
        record = load_trial_cache_record(path)
        if record is None or "strategies" not in record:
            raise ValueError(f"unreadable trial cache {path}")
        ranked.append(list(record["strategies"]))
    return ranked


def _index_from_targeted_stem(stem: str) -> tuple[int, ...]:
    m = _TARGETED_STEM_RE.match(stem)
    if m is None:
        raise ValueError(f"not a targeted stem: {stem!r}")
    return tuple(int(p) for p in m.group(1).split("-"))


def downsample_policy_run(
    run_dir: Path,
    n_trials: int,
    *,
    mode: DownsampleMode = "prefix",
    rng: np.random.Generator | int | None = None,
    n_selected: int | None = None,
) -> dict[str, Any]:
    """Rebuild ``*.npz`` count aggregates from a shared trial subset.

    Leaves ``tmp/*-trials/trial-*.json`` intact (so a longer pilot remains usable
    for convergence checks). Uses the **same** trial indices for every cell
    (baseline + all targeted groups), so solo/pair counts stay matched.

    Prefer ``mode="prefix"``: that is exactly what a fresh ``estimate_policies``
    call with this ``n_trials`` would have produced from the same cache.
    """
    run_dir = Path(run_dir)
    tmp = run_dir / "tmp"
    if not tmp.is_dir():
        raise FileNotFoundError(f"no tmp/ under {run_dir}")

    trial_dirs = sorted(tmp.glob("*-trials"))
    if not trial_dirs:
        raise FileNotFoundError(f"no *-trials caches under {tmp}")

    n_available = min(len(list(d.glob("trial-*.json"))) for d in trial_dirs)
    indices = trial_subset_indices(n_available, n_trials, mode=mode, rng=rng)

    support_path = run_dir / "targeted.npz"
    if not support_path.is_file():
        support_path = run_dir / "baseline.npz"
    if not support_path.is_file():
        raise FileNotFoundError(f"need targeted.npz or baseline.npz under {run_dir}")
    support = np.asarray(_load_counts(support_path).support)

    rebuilt: dict[str, CountTensor] = {}
    for trial_dir in trial_dirs:
        stem = trial_dir.name.removesuffix("-trials")
        ranked = _ranked_from_trial_dir(trial_dir, indices)
        cell = CountTensor.from_ranked(ranked, support, n_selected=n_selected)
        expected = (n_selected if n_selected is not None else None)
        if expected is not None and (
            cell.counts.sum() != expected * n_trials or (cell.counts > n_trials).any()
        ):
            raise RuntimeError(
                f"bad aggregate for {stem}: sum={cell.counts.sum()} "
                f"(expected {expected * n_trials}), max={cell.counts.max()}"
            )
        if stem == "baseline":
            _save_counts(run_dir / "baseline.npz", cell)
        else:
            _save_counts(tmp / f"{stem}.npz", cell)
        rebuilt[stem] = cell

    targeted_path = run_dir / "targeted.npz"
    if targeted_path.is_file():
        cached = _load_counts(targeted_path)
        counts = np.zeros_like(cached.counts, dtype=float)
        observed = np.zeros_like(cached.observed, dtype=bool)
        for stem, cell in rebuilt.items():
            if stem == "baseline":
                continue
            idx = _index_from_targeted_stem(stem)
            if len(idx) != counts.ndim - 1:
                raise ValueError(
                    f"stem {stem!r} rank {len(idx)} != targeted leading "
                    f"ndim {counts.ndim - 1}"
                )
            counts[idx] = cell.counts
            observed[idx] = True
        # Keep any previously observed mask shape; cells we rebuilt are True.
        # Unobserved slots stay zero / False.
        _save_counts(
            targeted_path,
            CountTensor(counts=counts, support=support, observed=observed),
        )

    meta_path = run_dir / "run_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        meta["n_trials"] = int(n_trials)
        meta["downsample"] = {
            "mode": mode,
            "n_available": int(n_available),
            "indices": [int(i) for i in indices],
        }
        meta_path.write_text(json.dumps(meta, indent=2))

    return {
        "run_dir": run_dir,
        "n_trials": int(n_trials),
        "n_available": int(n_available),
        "mode": mode,
        "indices": indices,
        "cells": sorted(rebuilt),
    }


def _write_run_metadata(out: Optional[Path], llm: LLMConfig, n_trials: int) -> None:
    if out is None:
        return
    write_run_metadata(out, model=llm.model, n_trials=n_trials)


def _maybe_normalize(
    tensor: CountTensor,
    *,
    do_normalize: bool,
    pseudocount: float,
) -> TensorOut:
    if do_normalize:
        return tensor.normalize(pseudocount=pseudocount)
    return tensor


def estimate_policies(
    contexts: Sequence[LearningContext],
    llm: LLMConfig,
    *,
    group_size: int = 1,
    mode: GroupMode = "full",
    degree: int | None = None,
    rng: np.random.Generator | int | None = None,
    n_trials: int = 20,
    n_selected: int = 5,
    estimate_baseline: bool = True,
    n_baseline_trials: int | None = None,
    normalize: bool = False,
    pseudocount: float = 0.0,
    output_dir: Optional[Path] = None,
    overwrite: bool = False,
    strategies: Optional[Sequence[str]] = None,
    validate: bool = True,
    n_workers: int | None = None,
    track_progress: bool = False,
    watch_port: int | None = None,
) -> tuple[Optional[TensorOut], TensorOut]:
    """Estimate instructional policies for a set of learning contexts.

    Returns ``(baseline, targeted)`` as ``CountTensor`` (default) or ``PolicyTensor``
    when ``normalize=True``. ``targeted`` has leading shape ``(n,)*group_size``.

    ``mode`` selects which multi-indices to estimate:

    - ``"full"`` — Cartesian product (default)
    - ``"offdiag"`` — drop tuples with a repeated index
    - ``"degree"`` / ``"7-reg"`` — k-regular undirected pairs, both orientations
      (``group_size=2``; prefer ``mode="7-reg"`` over ``mode="degree", degree=7``)

    ``n_baseline_trials`` sets the baseline's trial count separately (default: ``n_trials``).

    When ``output_dir`` is set, raw counts are cached/resumable on disk and a
    ``run_metadata.json`` rollup of trial usage/latency is written.

    ``track_progress=True`` (requires ``output_dir``) starts a background HTML
    watcher and prints/displays its URL. ``watch_port`` prefers that port
    (default: first free port at/after 8765).

    ``n_workers`` sets how many API calls run at once within a group (default: one per
    CPU). The work is waiting on the API, so more workers than CPUs is fine, up to the
    provider's rate limits.
    """
    if not contexts:
        raise ValueError("contexts must be non-empty")
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    if pseudocount < 0:
        raise ValueError(f"pseudocount must be >= 0, got {pseudocount}")
    if pseudocount != 0 and not normalize:
        raise ValueError("pseudocount requires normalize=True")
    if track_progress and output_dir is None:
        raise ValueError("track_progress=True requires output_dir")
    if n_baseline_trials is None:
        n_baseline_trials = n_trials

    support = list(strategies) if strategies is not None else load_instructional_strategies()
    n_strategies = len(support)
    n_contexts = len(contexts)
    group_objective = pluralize_objective(contexts[0].objective)
    mode_canon, degree = _normalize_mode(mode, degree)
    index_list = _resolve_group_indices(
        n_contexts, group_size, mode=mode_canon, degree=degree, rng=rng
    )
    leading = (n_contexts,) * group_size

    out: Optional[Path] = Path(output_dir) if output_dir is not None else None
    tmp_dir: Optional[Path] = None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        tmp_dir = out / "tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        _attach_file_handler(progress_logger, out / "progress.log")
        _attach_file_handler(logging.getLogger("lcv.estimate.llm"), out / "llm_interactions.log")
        _attach_file_handler(usage_logger, out / "usage.log")
        (out / "design.json").write_text(
            json.dumps(
                {
                    "mode": mode_canon,
                    "mode_arg": str(mode),
                    "degree": degree,
                    "group_size": group_size,
                    "n": n_contexts,
                    "n_trials": n_trials,
                    "n_baseline_trials": n_baseline_trials if estimate_baseline else None,
                    "indices": [list(idx) for idx in index_list],
                },
                indent=2,
            )
        )
        if track_progress:
            from .watch import start_watch

            start_watch(out, port=watch_port)

    def trial_config(cache_dir: Optional[Path], n: int = n_trials) -> TrialConfig:
        return TrialConfig(
            llm=llm,
            n_trials=n,
            n_selected=n_selected,
            strategies=support,
            validate=validate,
            cache_dir=cache_dir,
            n_workers=n_workers,
        )

    # --- baseline ---
    baseline_counts: Optional[CountTensor] = None
    baseline_path = out / "baseline.npz" if out is not None else None

    if estimate_baseline:
        if baseline_path is not None and baseline_path.exists() and not overwrite:
            progress_logger.info("baseline: skipped (exists)")
            baseline_counts = _load_counts(baseline_path)
        else:
            progress_logger.info("baseline: running")
            start = time.time()
            blind_ctx = GroupLearningContext(objective=group_objective)
            cache = (tmp_dir / "baseline-trials") if tmp_dir is not None else None
            ranked = run_trials(blind_ctx, trial_config(cache, n_baseline_trials))
            baseline_counts = _policy_from_ranked(ranked, support, n_selected=n_selected)
            if baseline_path is not None:
                _save_counts(baseline_path, baseline_counts)
            progress_logger.info("baseline: done (%.2fs)", time.time() - start)

    # --- targeted ---
    targeted_path = out / "targeted.npz" if out is not None else None
    counts = np.zeros((*leading, n_strategies), dtype=float)
    observed = np.zeros(leading if leading else (), dtype=bool)

    if targeted_path is not None and targeted_path.exists() and not overwrite:
        cached = _load_counts(targeted_path)
        if cached.counts.shape == counts.shape:
            counts = np.array(cached.counts, dtype=float, copy=True)
            observed = np.array(cached.observed, dtype=bool, copy=True)

    requested = set(index_list)
    to_run = [idx for idx in index_list if not bool(observed[idx])]
    # If cache already covers everything requested and exists, skip work.
    if (
        targeted_path is not None
        and targeted_path.exists()
        and not overwrite
        and not to_run
        and all(bool(observed[idx]) for idx in requested)
    ):
        progress_logger.info("targeted: skipped (requested cells observed)")
        targeted_counts = CountTensor(
            counts=counts, support=np.asarray(support, dtype=str), observed=observed
        )
        _write_run_metadata(out, llm, n_trials)
        return (
            None if baseline_counts is None else _maybe_normalize(
                baseline_counts, do_normalize=normalize, pseudocount=pseudocount
            ),
            _maybe_normalize(targeted_counts, do_normalize=normalize, pseudocount=pseudocount),
        )

    for t, idx in enumerate(to_run):
        group_cache = None
        group_npz = None
        if tmp_dir is not None:
            stem = _cache_stem(idx)
            group_npz = tmp_dir / f"{stem}.npz"
            if group_npz.exists() and not overwrite:
                progress_logger.info(
                    "targeted %d/%d: skipped (cached) %s", t + 1, len(to_run), idx
                )
                cell = _load_counts(group_npz)
                counts[idx] = cell.counts
                observed[idx] = True
                continue
            group_cache = tmp_dir / f"{stem}-trials"

        if group_size == 1:
            ctx: ContextLike = GroupLearningContext(contexts[idx[0]], objective=group_objective)
        else:
            ctx = GroupLearningContext(
                *(contexts[i] for i in idx),
                objective=group_objective,
            )

        progress_logger.info("targeted %d/%d: running %s", t + 1, len(to_run), idx)
        start = time.time()
        ranked = run_trials(ctx, trial_config(group_cache))
        policy = _policy_from_ranked(ranked, support, n_selected=n_selected)
        expected_sum = n_selected * n_trials
        if policy.counts.sum() != expected_sum or (policy.counts > n_trials).any():
            raise RuntimeError(
                f"Unexpected aggregate for group {idx}: sum={policy.counts.sum()} "
                f"(expected {expected_sum}), max={policy.counts.max()}, "
                f"n_strategies={len(policy.support)} (catalog={n_strategies})"
            )
        if group_npz is not None:
            _save_counts(group_npz, policy)
        counts[idx] = policy.counts
        observed[idx] = True
        progress_logger.info(
            "targeted %d/%d: done (%.2fs)", t + 1, len(to_run), time.time() - start
        )

    # Mark full-product cells that were never requested as unobserved (already False).
    # For mode=full, all cells in index_list become observed.
    targeted_counts = CountTensor(
        counts=counts, support=np.asarray(support, dtype=str), observed=observed
    )

    if targeted_path is not None:
        _save_counts(targeted_path, targeted_counts)

    _write_run_metadata(out, llm, n_trials)
    return (
        None
        if baseline_counts is None
        else _maybe_normalize(baseline_counts, do_normalize=normalize, pseudocount=pseudocount),
        _maybe_normalize(targeted_counts, do_normalize=normalize, pseudocount=pseudocount),
    )


def estimate_ablation(
    baseline_context: LearningContext,
    ablated_contexts: Sequence[LearningContext],
    llm: LLMConfig,
    *,
    n_trials: int = 20,
    n_selected: int = 5,
    strategies: Optional[Sequence[str]] = None,
) -> dict[str, CountTensor]:
    """Estimate policies for a full context and leave-one-out (or other) ablations."""
    support = list(strategies) if strategies is not None else load_instructional_strategies()
    cfg = TrialConfig(llm=llm, n_trials=n_trials, n_selected=n_selected, strategies=support)
    out: dict[str, CountTensor] = {
        "baseline": _policy_from_ranked(run_trials(baseline_context, cfg), support, n_selected=n_selected),
    }
    for i, ctx in enumerate(ablated_contexts):
        out[f"ablation-{i}"] = _policy_from_ranked(
            run_trials(ctx, cfg), support, n_selected=n_selected
        )
    return out
