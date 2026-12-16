"""Run strategy-selection trials described by a JSON config.

    python -m lcv config.json --dry-run
    python -m lcv config.json

Config keys (relative paths resolve against the config file's folder)::

    {
      "contexts_file": "../outputs/contexts.jsonl",
      "limit": 4,
      "n_selected": 5,
      "n_workers": 50,
      "output_dir": "../runs/{model}/reasoning-{reasoning_effort}",
      "models": ["gpt-6-luna:low", "claude-haiku-5-5:low"],
      "conditions": {
        "solo-policies": {"n_trials": 50},
        "pair-policies": {"n_trials": 50, "group_size": 2, "mode": "7-reg", "seed": 42, "baseline_trials": 50}
      }
    }

- ``contexts_file``: JSONL of ``LearningContext.to_dict()`` rows; omit for the bundled example.
- ``limit``: use only the first N contexts.
- ``n_workers``: API calls run at once (default: one per CPU). Calls mostly wait on the
  network, so going well above the CPU count is fine; the ceiling is the provider's rate limit.
- ``output_dir``: run folder, one subfolder per condition. ``{model}`` and ``{reasoning_effort}``
  are filled in per model. Runs are cached and resumable: rerun the same config to pick up
  where it stopped. Omit to run without caching.
- ``models``: ``"<model id>:<reasoning effort>"``, or just ``"<model id>"`` for the provider's
  default effort. The suffix counts as an effort only if it's one of ``EFFORTS``, so model ids
  that contain colons (e.g. OpenAI fine-tunes) pass through whole.
- Each condition takes ``n_trials`` (required), ``group_size`` (1), ``mode`` ("full",
  "offdiag", or k-reg such as "7-reg"), ``seed`` (42, for k-reg pair graphs), and
  ``baseline_trials`` (omit to skip the objective-only baseline policy).

API keys are read from the environment or a ``.env`` file (``ANTHROPIC_API_KEY``,
``OPENAI_API_KEY``, ``GEMINI_API_KEY``).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import find_dotenv, load_dotenv

from .compare import compare_policies
from .context import Characteristic, LearningContext
from .estimate import CountTensor, estimate_policies
from .estimate.estimate import _normalize_mode, _resolve_group_indices
from .examples import load_example
from .llm import LLMConfig

CONFIG_KEYS = {"contexts_file", "limit", "n_selected", "n_workers", "output_dir", "models", "conditions"}
CONDITION_KEYS = {"n_trials", "group_size", "mode", "seed", "baseline_trials"}
#: Reasoning-effort names across providers; which ones a model accepts is up to its provider.
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


class ConfigError(ValueError):
    pass


@dataclass
class Condition:
    name: str
    n_trials: int
    group_size: int = 1
    mode: str = "full"
    seed: int = 42
    baseline_trials: Optional[int] = None

    def groups(self, n_contexts: int) -> List[Tuple[int, ...]]:
        mode, degree = _normalize_mode(self.mode, None)
        return _resolve_group_indices(
            n_contexts, self.group_size, mode=mode, degree=degree,
            rng=np.random.default_rng(self.seed),
        )


@dataclass
class RunConfig:
    contexts: List[LearningContext]
    source: str
    n_selected: int
    n_workers: Optional[int]
    output_dir: Optional[str]
    models: List[LLMConfig]
    conditions: List[Condition]

    def run_dir(self, llm: LLMConfig, condition: Condition) -> Optional[Path]:
        if self.output_dir is None:
            return None
        root = self.output_dir.format(model=llm.model, reasoning_effort=llm.reasoning_effort or "default")
        return Path(root) / condition.name


def load_contexts(path: Path) -> List[LearningContext]:
    """Read one ``LearningContext.to_dict()`` row per line."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [
        LearningContext(
            [Characteristic(**c) for c in row["characteristics"]],
            row["objective"],
            row.get("preamble", ""),
        )
        for row in rows
    ]


def parse_model(spec: str) -> LLMConfig:
    """``"gemini-3.5-flash-lite:low"`` -> model id plus reasoning effort."""
    model, sep, effort = spec.rpartition(":")
    if sep and effort in EFFORTS:
        return LLMConfig(model=model, reasoning_effort=effort)
    return LLMConfig(model=spec)


def _label(llm: LLMConfig) -> str:
    return f"{llm.model}:{llm.reasoning_effort}" if llm.reasoning_effort else llm.model


def _check_keys(data: Dict[str, Any], allowed: set, where: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {sorted(unknown)}; allowed: {sorted(allowed)}")


def load_config(path: Path) -> RunConfig:
    raw = json.loads(path.read_text())
    _check_keys(raw, CONFIG_KEYS, "config")
    base = path.resolve().parent

    if "contexts_file" in raw:
        contexts_path = (base / raw["contexts_file"]).resolve()
        contexts = load_contexts(contexts_path)
        source = str(contexts_path)
    else:
        contexts = [load_example("learner-context")["context"]]
        source = "bundled learner-context example"
    if raw.get("limit") is not None:
        contexts = contexts[: int(raw["limit"])]

    models = [parse_model(spec) for spec in raw.get("models") or []]
    if not models:
        raise ConfigError("config needs at least one entry in 'models'")

    conditions = []
    for name, spec in (raw.get("conditions") or {}).items():
        _check_keys(spec, CONDITION_KEYS, f"condition {name!r}")
        if "n_trials" not in spec:
            raise ConfigError(f"condition {name!r} needs 'n_trials'")
        conditions.append(Condition(name=name, **spec))
    if not conditions:
        raise ConfigError("config needs at least one entry in 'conditions'")

    output_dir = raw.get("output_dir")
    if output_dir is not None:
        output_dir = str((base / output_dir).resolve())
        if len(models) > 1 and "{model}" not in output_dir:
            raise ConfigError("'output_dir' needs a {model} placeholder when the config lists several models")

    return RunConfig(
        contexts=contexts,
        source=source,
        n_selected=int(raw.get("n_selected", 5)),
        n_workers=raw.get("n_workers"),
        output_dir=output_dir,
        models=models,
        conditions=conditions,
    )


def _check_existing(out: Path, condition: Condition, groups: List[Tuple[int, ...]], n_contexts: int) -> Optional[str]:
    """Why an existing run folder doesn't match this condition, or None when it does (or is new)."""
    design_path = out / "design.json"
    if not design_path.exists():
        return None
    design = json.loads(design_path.read_text())
    expected = {
        "n": n_contexts,
        "group_size": condition.group_size,
        "n_trials": condition.n_trials,
        "indices": sorted(list(g) for g in groups),
    }
    found = {
        "n": design.get("n"),
        "group_size": design.get("group_size"),
        "n_trials": design.get("n_trials"),
        "indices": sorted(design.get("indices") or []),
    }
    if condition.baseline_trials is not None:
        expected["n_baseline_trials"] = condition.baseline_trials
        found["n_baseline_trials"] = design.get("n_baseline_trials") or design.get("n_trials")
    diffs = [key for key in expected if expected[key] != found[key]]
    if diffs:
        return f"{out} already holds a run with a different {', '.join(diffs)}"
    return None


def _top(counts: np.ndarray, support: np.ndarray, k: int = 5) -> str:
    total = counts.sum()
    order = np.argsort(-counts, kind="stable")[:k]
    return ", ".join(f"{support[i]} ({counts[i] / total:.0%})" for i in order if counts[i] > 0)


def _summarize(baseline: Optional[CountTensor], targeted: CountTensor) -> None:
    support = targeted.support
    cells = np.stack([counts for _, counts in targeted.items()])
    if baseline is not None:
        print(f"  baseline: {_top(np.asarray(baseline), support)}")
    print(f"  targeted, pooled over {len(cells)} group(s): {_top(cells.sum(axis=0), support)}")
    if baseline is not None:
        metrics = compare_policies(baseline, cells, pseudocount=0.5)
        print(
            "  baseline vs targeted, mean over groups (pseudocount 0.5): "
            + " ".join(f"{key}={metrics[key]:.4f}" for key in ("js", "tvd", "kl"))
        )


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m lcv",
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[1:]),
    )
    parser.add_argument("config", type=Path, help="path to the run's config.json")
    parser.add_argument("--dry-run", action="store_true", help="print the design; no API calls")
    parser.add_argument("--watch", action="store_true", help="serve the live dashboard for each run")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except (ConfigError, TypeError, json.JSONDecodeError) as e:
        parser.error(f"{args.config}: {e}")
    load_dotenv(find_dotenv(usecwd=True))

    n_contexts = len(config.contexts)
    print(f"{n_contexts} context(s) from {config.source}")
    plan = []
    for condition in config.conditions:
        groups = condition.groups(n_contexts)
        if not groups:
            parser.error(f"condition {condition.name!r}: mode {condition.mode} leaves no groups")
        for llm in config.models:
            out = config.run_dir(llm, condition)
            if out is not None:
                problem = _check_existing(out, condition, groups, n_contexts)
                if problem:
                    parser.error(f"{problem}; point 'output_dir' somewhere new or delete that folder")
            plan.append((llm, condition, groups, out))

    total = 0
    for llm, condition, groups, out in plan:
        n_calls = condition.n_trials * len(groups) + (condition.baseline_trials or 0)
        total += n_calls
        baseline = f"; baseline {condition.baseline_trials} trials" if condition.baseline_trials else ""
        print(
            f"{_label(llm)} / {condition.name}: "
            f"{len(groups)} group(s) of {condition.group_size} x {condition.n_trials} trials{baseline} "
            f"= {n_calls:,} calls" + (f" -> {out}" if out else "")
        )
    print(f"total: {total:,} API calls before retries (cached trials are skipped)")
    if args.dry_run:
        return

    for llm, condition, groups, out in plan:
        print(f"\n{_label(llm)} / {condition.name}")
        baseline, targeted = estimate_policies(
            config.contexts, llm,
            group_size=condition.group_size, mode=condition.mode,
            rng=np.random.default_rng(condition.seed),
            n_trials=condition.n_trials, n_selected=config.n_selected, n_workers=config.n_workers,
            estimate_baseline=condition.baseline_trials is not None,
            n_baseline_trials=condition.baseline_trials,
            output_dir=out, track_progress=args.watch and out is not None,
        )
        assert isinstance(targeted, CountTensor)
        _summarize(baseline, targeted)


if __name__ == "__main__":
    main()
