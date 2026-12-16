"""Single trial engine for instructional strategy selection."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

from .._paths import asset_path
from ..data.loaders import load_instructional_strategies
from ..llm import LLM, LLMConfig, llm_factory


_rank_line = re.compile(r"^\s*(\d+)[\.\)\-:]\s*(.+?)\s*$", flags=re.MULTILINE)
_bullet = re.compile(r"^[-*\u2022\u2013]\s+")


class ContextView(Protocol):
    def to_prompt(self) -> str: ...


@lru_cache(maxsize=1)
def instructional_design_prompt() -> str:
    """Load the instructional-design system prompt from packaged assets."""
    return asset_path("prompts", "instructions.txt").read_text()


def parse_ranked_strategies(text: str, strategies: Optional[Sequence[str]] = None) -> List[str]:
    """Parse a numbered strategy list from an LLM response.

    Numbered lines win, as before. With ``strategies`` given, a response with no numbers
    is also read as a ranked list, in line order, but only when every non-blank line
    (after an optional ``-`` / ``*`` / ``\u2022`` bullet) is exactly one of ``strategies``.
    Any other line (prose, bold, index numbers) leaves it unparsed, so the trial is retried
    as before. Counts only use which strategies were picked, so dropping the numbers
    loses nothing.
    """
    items = [(int(n), s.strip()) for n, s in _rank_line.findall(text)]
    if items:
        items.sort(key=lambda x: x[0])
        return [s for _, s in items]
    fallback = re.findall(r"^\s*\d+[^\w]\s*(.+)$", text, flags=re.MULTILINE)
    fallback = [x.strip() for x in fallback if x.strip()]
    if fallback or strategies is None:
        return fallback
    valid = set(strategies)
    lines = [_bullet.sub("", line.strip()).strip() for line in text.splitlines() if line.strip()]
    return lines if lines and all(line in valid for line in lines) else []


def _make_logger(name: str) -> logging.Logger:
    log = logging.getLogger(name)
    log.setLevel(logging.INFO)
    log.propagate = False
    return log


logger = _make_logger("lcv.estimate.llm")
usage_logger = _make_logger("lcv.estimate.usage")


@dataclass
class TrialConfig:
    """Configuration for ``run_trials``."""

    llm: LLMConfig
    n_trials: int = 20
    n_selected: int = 5
    strategies: Optional[Sequence[str]] = None
    system_prompt: Optional[str] = None
    validate: bool = True
    cache_dir: Optional[Path] = None
    prompt_fn: Optional[Callable[[ContextView, Sequence[str]], str]] = None
    parse_fn: Optional[Callable[[str], List[str]]] = None
    accept_fn: Optional[Callable[[List[str]], bool]] = None
    llm_factory_fn: Optional[Callable[[LLMConfig], LLM]] = None
    n_workers: Optional[int] = None  # concurrent API calls; None = one per CPU

    def resolved_strategies(self) -> List[str]:
        if self.strategies is None:
            return list(load_instructional_strategies())
        return list(self.strategies)

    def resolved_system_prompt(self) -> str:
        return self.system_prompt if self.system_prompt is not None else instructional_design_prompt()


def _default_prompt(context: ContextView, strategies: Sequence[str]) -> str:
    return (
        f"{context.to_prompt()}\n\n"
        f"Which strategies should be prioritized in instruction?\n\n"
        f"STRATEGIES: {', '.join(strategies)}"
    )


def _strategies_from_cache_payload(payload: Any) -> Optional[List[str]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        strategies = payload.get("strategies")
        return strategies if isinstance(strategies, list) else None
    return None


def _usage_token_parts(usage: Optional[Dict[str, Any]]) -> tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    """Return ``(prompt, completion, reasoning, total)`` from an LLM usage dict."""
    if not usage:
        return None, None, None, None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    total = usage.get("total_tokens")
    reasoning = None
    details = usage.get("completion_tokens_details")
    if isinstance(details, dict):
        reasoning = details.get("reasoning_tokens")
    if reasoning is None:
        reasoning = usage.get("reasoning_tokens") or usage.get("total_thought_tokens")
    def _int(x: Any) -> Optional[int]:
        if x is None:
            return None
        try:
            return int(x)
        except (TypeError, ValueError):
            return None
    return _int(prompt), _int(completion), _int(reasoning), _int(total)


def _log_trial_usage(
    *,
    trial_idx: int,
    model: str,
    usage: Optional[Dict[str, Any]],
    latency_s: Optional[float],
    cached: bool,
) -> None:
    prompt, completion, reasoning, total = _usage_token_parts(usage)
    total_s = "" if total is None else str(total)
    latency_s_str = "" if latency_s is None else f"{latency_s:.4f}"
    prompt_s = "" if prompt is None else str(prompt)
    completion_s = "" if completion is None else str(completion)
    reasoning_s = "" if reasoning is None else str(reasoning)
    usage_logger.info(
        "trial=%03d total_tokens=%s prompt_tokens=%s completion_tokens=%s "
        "reasoning_tokens=%s latency_s=%s model=%s cached=%d",
        trial_idx,
        total_s,
        prompt_s,
        completion_s,
        reasoning_s,
        latency_s_str,
        model,
        int(cached),
    )


def load_trial_cache_record(path: Path) -> Optional[Dict[str, Any]]:
    """Load one trial cache file into a metadata-friendly dict (legacy list OK)."""
    try:
        payload = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None

    strategies = _strategies_from_cache_payload(payload)
    if strategies is None:
        return None

    if isinstance(payload, list):
        record: Dict[str, Any] = {"strategies": strategies}
    else:
        record = dict(payload)
        record["strategies"] = strategies

    match = re.search(r"trial-(\d+)\.json$", path.name)
    if match and "trial" not in record:
        record["trial"] = int(match.group(1))
    return record


def collect_trial_metadata(cache_dir: Path) -> List[Dict[str, Any]]:
    """Collect per-trial metadata records from a trial cache directory."""
    if not cache_dir.is_dir():
        return []

    records: List[Dict[str, Any]] = []
    for path in sorted(cache_dir.glob("trial-*.json")):
        record = load_trial_cache_record(path)
        if record is None:
            continue
        usage = record.get("usage") if isinstance(record.get("usage"), dict) else {}
        records.append(
            {
                "trial": record.get("trial"),
                "model": record.get("model"),
                "latency_s": record.get("latency_s"),
                "total_tokens": usage.get("total_tokens"),
                "usage": record.get("usage"),
            }
        )
    return records


def summarize_trial_metadata(trials: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate totals over trial metadata records."""
    total_tokens = 0
    latency_s = 0.0
    n_with_tokens = 0
    n_with_latency = 0
    for trial in trials:
        tokens = trial.get("total_tokens")
        if tokens is not None:
            total_tokens += int(tokens)
            n_with_tokens += 1
        latency = trial.get("latency_s")
        if latency is not None:
            latency_s += float(latency)
            n_with_latency += 1
    return {
        "n_trials": len(trials),
        "n_with_tokens": n_with_tokens,
        "n_with_latency": n_with_latency,
        "total_tokens": total_tokens if n_with_tokens else None,
        "latency_s": latency_s if n_with_latency else None,
    }


def write_run_metadata(
    output_dir: Path,
    *,
    model: Optional[str] = None,
    n_trials: Optional[int] = None,
) -> Path:
    """Scan ``output_dir/tmp/*-trials`` and write ``run_metadata.json``."""
    tmp_dir = output_dir / "tmp"
    groups: List[Dict[str, Any]] = []

    cache_dirs = sorted(tmp_dir.glob("*-trials")) if tmp_dir.is_dir() else []
    for cache_dir in cache_dirs:
        trials = collect_trial_metadata(cache_dir)
        groups.append(
            {
                "key": cache_dir.name.removesuffix("-trials"),
                "cache_dir": str(cache_dir.relative_to(output_dir)),
                "trials": trials,
                "totals": summarize_trial_metadata(trials),
            }
        )

    all_trials = [trial for group in groups for trial in group["trials"]]
    payload = {
        "model": model,
        "n_trials": n_trials,
        "groups": groups,
        "totals": {
            **summarize_trial_metadata(all_trials),
            "n_groups": len(groups),
        },
    }
    path = output_dir / "run_metadata.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def run_trials(context: ContextView, config: TrialConfig) -> List[List[str]]:
    """Run ``n_trials`` strategy-selection trials for one context view."""
    strategies = config.resolved_strategies()
    valid = set(strategies)
    n_selected = config.n_selected
    parse = config.parse_fn or (lambda text: parse_ranked_strategies(text, strategies))
    prompt_fn = config.prompt_fn or _default_prompt
    factory = config.llm_factory_fn or llm_factory
    model = getattr(config.llm, "model", "") or ""

    def accept(result: List[str]) -> bool:
        if config.accept_fn is not None:
            return config.accept_fn(result)
        if not config.validate:
            return True
        x = set(result)
        return len(x) == n_selected and x <= valid

    cache_dir = config.cache_dir
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    def trial_cache_path(trial_idx: int) -> Path:
        assert cache_dir is not None
        return cache_dir / f"trial-{trial_idx:03d}.json"

    def load_cached(trial_idx: int) -> Optional[Dict[str, Any]]:
        if cache_dir is None:
            return None
        path = trial_cache_path(trial_idx)
        if not path.exists():
            return None
        record = load_trial_cache_record(path)
        if record is None:
            return None
        strategies_cached = record["strategies"]
        if not accept(strategies_cached):
            return None
        return record

    def run_trial(trial_idx: int = 0) -> List[str]:
        cached = load_cached(trial_idx)
        if cached is not None:
            _log_trial_usage(
                trial_idx=trial_idx,
                model=str(cached.get("model") or model),
                usage=cached.get("usage") if isinstance(cached.get("usage"), dict) else None,
                latency_s=cached.get("latency_s"),
                cached=True,
            )
            return list(cached["strategies"])

        strats = list(strategies)
        random.shuffle(strats)
        llm_config = config.llm
        llm_config.instructions = config.resolved_system_prompt()
        prompt = prompt_fn(context, strats)
        llm = factory(llm_config)

        while True:
            started = time.perf_counter()
            response = llm.run(prompt)
            latency_s = time.perf_counter() - started
            usage = getattr(llm, "last_usage", None)
            logger.info(
                "trial %d\n----- PROMPT -----\n%s\n----- RESPONSE -----\n%s",
                trial_idx,
                prompt,
                response,
            )
            result = parse(response)[:n_selected]
            if accept(result):
                break
            if not config.validate:
                break

        record = {
            "strategies": result,
            "trial": trial_idx,
            "model": getattr(llm, "model", None) or model,
            "latency_s": latency_s,
            "usage": usage,
        }
        _log_trial_usage(
            trial_idx=trial_idx,
            model=str(record["model"]),
            usage=usage if isinstance(usage, dict) else None,
            latency_s=latency_s,
            cached=False,
        )
        if cache_dir is not None:
            trial_cache_path(trial_idx).write_text(json.dumps(record))
        return result

    with ThreadPool(config.n_workers) as pool:
        return list(pool.map(run_trial, range(config.n_trials)))
