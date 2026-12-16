"""Near-real-time HTML watcher for ``estimate_policies`` run directories.

Usage::

    python -m lcv.estimate.watch path/to/runs/.../pair-policies
    python -m lcv.estimate.watch path/to/run --port 8765 --interval 1
"""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

_USAGE_RE = re.compile(
    r"trial=(?P<trial>\d+)\s+total_tokens=(?P<tokens>\S*)"
    r"(?:\s+prompt_tokens=(?P<prompt>\S*))?"
    r"(?:\s+completion_tokens=(?P<completion>\S*))?"
    r"(?:\s+reasoning_tokens=(?P<reasoning>\S*))?"
    r"\s+latency_s=(?P<latency>\S*)\s+model=(?P<model>\S+)\s+cached=(?P<cached>\d+)"
)
_PROGRESS_RUNNING_RE = re.compile(
    r"targeted\s+(?P<i>\d+)/(?P<n>\d+):\s+running\s+(?P<idx>.+)$"
)
_PROGRESS_DONE_RE = re.compile(
    r"targeted\s+(?P<i>\d+)/(?P<n>\d+):\s+done\s+\((?P<secs>[0-9.]+)s\)"
)
_PROGRESS_SKIP_RE = re.compile(
    r"targeted\s+(?P<i>\d+)/(?P<n>\d+):\s+skipped\s+\(cached\)\s+(?P<idx>.+)$"
)
_MAX_HEATMAP_CELLS = 64 * 64
_SPARKLINE_N = 40

# USD per 1M tokens (Gemini API paid tier; output includes thinking/reasoning).
# Source: https://ai.google.dev/gemini-api/docs/pricing — update as models change.
_MODEL_PRICES_PER_M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-pro": (1.25, 10.00),
    # Anthropic API (https://platform.claude.com/docs/en/about-claude/pricing)
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    # OpenAI API (https://developers.openai.com/api/docs/pricing)
    "gpt-6-luna": (0.10, 0.50),
}


def _prices_for_model(model: str | None) -> tuple[float, float] | None:
    if not model:
        return None
    if model in _MODEL_PRICES_PER_M:
        return _MODEL_PRICES_PER_M[model]
    # prefix / versioned aliases
    for key, prices in _MODEL_PRICES_PER_M.items():
        if model.startswith(key) or key.startswith(model):
            return prices
    return None


def _opt_int(s: str | None) -> int | None:
    if s is None or s == "":
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _cost_usd(
    prompt: int,
    completion: int,
    *,
    reasoning: int = 0,
    input_per_m: float,
    output_per_m: float,
) -> float:
    # Thinking/reasoning billed at output rate (Gemini); avoid double-count if
    # completion already includes reasoning (common when details are absent).
    out_tokens = completion + reasoning
    return (prompt / 1e6) * input_per_m + (out_tokens / 1e6) * output_per_m


def _sample_io_ratio(run_dir: Path, *, max_files: int = 80) -> dict[str, Any] | None:
    """I/O mix from trial JSON caches (for usage.log lines without prompt/completion)."""
    tmp = run_dir / "tmp"
    if not tmp.is_dir():
        return None
    dirs = sorted(tmp.glob("*-trials"), key=lambda p: p.stat().st_mtime, reverse=True)[:12]
    prompt_sum = completion_sum = reasoning_sum = total_sum = 0
    n = 0
    model = None
    for d in dirs:
        for path in sorted(d.glob("trial-*.json"), key=lambda p: p.stat().st_mtime, reverse=True)[
            : max(1, max_files // max(len(dirs), 1))
        ]:
            try:
                rec = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            if not isinstance(rec, dict):
                continue
            usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
            p = usage.get("prompt_tokens")
            c = usage.get("completion_tokens")
            t = usage.get("total_tokens")
            r = None
            details = usage.get("completion_tokens_details")
            if isinstance(details, dict):
                r = details.get("reasoning_tokens")
            if p is None or c is None:
                continue
            prompt_sum += int(p)
            completion_sum += int(c)
            reasoning_sum += int(r or 0)
            total_sum += int(t) if t is not None else int(p) + int(c) + int(r or 0)
            n += 1
            if model is None:
                model = rec.get("model")
            if n >= max_files:
                break
        if n >= max_files:
            break
    if n < 1 or total_sum < 1:
        return None
    return {
        "n_samples": n,
        "model": model,
        "prompt_frac": prompt_sum / total_sum,
        "completion_frac": completion_sum / total_sum,
        "reasoning_frac": reasoning_sum / total_sum,
        "mean_prompt": prompt_sum / n,
        "mean_completion": completion_sum / n,
        "mean_reasoning": reasoning_sum / n,
        "mean_total": total_sum / n,
    }


def _stable_io_ratio(run_dir: Path) -> dict[str, Any] | None:
    """Frozen I/O fractions so cost stays monotonic in ``total_tokens``."""
    cache_path = run_dir / ".watch_io_ratio.json"
    sample = _sample_io_ratio(run_dir)
    if sample is None:
        if cache_path.is_file():
            try:
                return json.loads(cache_path.read_text())
            except (json.JSONDecodeError, OSError):
                return None
        return None
    cached: dict[str, Any] | None = None
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text())
        except (json.JSONDecodeError, OSError):
            cached = None
    if cached is None or int(sample["n_samples"]) > int(cached.get("n_samples", 0)):
        payload = {
            "n_samples": sample["n_samples"],
            "model": sample.get("model"),
            "prompt_frac": sample["prompt_frac"],
            "completion_frac": sample["completion_frac"],
            "reasoning_frac": sample["reasoning_frac"],
        }
        try:
            cache_path.write_text(json.dumps(payload, indent=2))
        except OSError:
            pass
        return payload
    return cached

def _tail_lines(path: Path, n: int = 15) -> list[str]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return []
    return lines[-n:]


def _parse_usage_log(path: Path) -> dict[str, Any]:
    """Summarize usage.log: totals, I/O split when present, sparkline latencies."""
    empty = {
        "n_trials": 0,
        "n_cached": 0,
        "n_with_tokens": 0,
        "n_with_latency": 0,
        "n_with_io": 0,
        "total_tokens": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "latency_s": None,
        "latencies": [],
        "cached_flags": [],
        "model": None,
    }
    if not path.is_file():
        return empty
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return empty

    n_trials = 0
    n_cached = 0
    n_with_tokens = 0
    n_with_latency = 0
    n_with_io = 0
    total_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    latency_s = 0.0
    latencies: list[float] = []
    cached_flags: list[bool] = []
    model: str | None = None

    for line in text.splitlines():
        m = _USAGE_RE.search(line)
        if not m:
            continue
        n_trials += 1
        tokens_s = m.group("tokens")
        lat_s = m.group("latency")
        cached = bool(int(m.group("cached")))
        if cached:
            n_cached += 1
        if model is None:
            model = m.group("model") or None
        if tokens_s != "":
            total_tokens += int(float(tokens_s))
            n_with_tokens += 1
        prompt = _opt_int(m.groupdict().get("prompt"))
        completion = _opt_int(m.groupdict().get("completion"))
        reasoning = _opt_int(m.groupdict().get("reasoning"))
        if prompt is not None and completion is not None:
            prompt_tokens += prompt
            completion_tokens += completion
            reasoning_tokens += reasoning or 0
            n_with_io += 1
        lat: float | None = None
        if lat_s != "":
            lat = float(lat_s)
            latency_s += lat
            n_with_latency += 1
        latencies.append(lat if lat is not None else float("nan"))
        cached_flags.append(cached)

    return {
        "n_trials": n_trials,
        "n_cached": n_cached,
        "n_with_tokens": n_with_tokens,
        "n_with_latency": n_with_latency,
        "n_with_io": n_with_io,
        "total_tokens": total_tokens if n_with_tokens else None,
        "prompt_tokens": prompt_tokens if n_with_io else None,
        "completion_tokens": completion_tokens if n_with_io else None,
        "reasoning_tokens": reasoning_tokens if n_with_io else None,
        "latency_s": latency_s if n_with_latency else None,
        "latencies": latencies[-_SPARKLINE_N:],
        "cached_flags": cached_flags[-_SPARKLINE_N:],
        "model": model,
    }


def _estimate_cost(
    usage: dict[str, Any],
    run_dir: Path,
    progress: dict[str, Any],
) -> dict[str, Any]:
    """USD spend so far (+ projected) from I/O tokens × model price card."""
    out: dict[str, Any] = {
        "model": usage.get("model"),
        "input_per_m": None,
        "output_per_m": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "cost_usd": None,
        "projected_usd": None,
        "source": None,
        "note": None,
    }
    total = usage.get("total_tokens")
    if not total:
        out["note"] = "no token totals yet"
        return out
    total = int(total)
    model = usage.get("model")
    n_trials = int(usage.get("n_trials") or 0)
    n_io = int(usage.get("n_with_io") or 0)

    # Exact I/O sums only when every usage.log line has prompt/completion.
    if (
        n_io > 0
        and n_trials > 0
        and n_io == n_trials
        and usage.get("prompt_tokens") is not None
        and usage.get("completion_tokens") is not None
    ):
        prompt = int(usage["prompt_tokens"])
        completion = int(usage["completion_tokens"])
        reasoning = int(usage.get("reasoning_tokens") or 0)
        out["source"] = "usage.log (I/O per line)"
    else:
        ratio = _stable_io_ratio(run_dir)
        if ratio is None:
            out["note"] = "need prompt/completion in usage.log or trial JSON"
            return out
        prompt = int(round(total * ratio["prompt_frac"]))
        completion = int(round(total * ratio["completion_frac"]))
        reasoning = int(round(total * ratio["reasoning_frac"]))
        model = model or ratio.get("model")
        out["source"] = f"total_tokens × stable I/O mix (n={ratio['n_samples']})"
        out["model"] = model

    prices = _prices_for_model(model)
    if prices is None:
        out["note"] = f"no price card for model {model!r}"
        out["prompt_tokens"] = prompt
        out["completion_tokens"] = completion
        out["reasoning_tokens"] = reasoning
        return out
    inp, outp = prices
    out["input_per_m"] = inp
    out["output_per_m"] = outp
    out["prompt_tokens"] = prompt
    out["completion_tokens"] = completion
    out["reasoning_tokens"] = reasoning
    bill_reasoning = reasoning
    if reasoning and abs((prompt + completion) - total) <= max(2, total // 1000):
        bill_reasoning = 0
    cost = _cost_usd(
        prompt, completion, reasoning=bill_reasoning, input_per_m=inp, output_per_m=outp
    )
    out["cost_usd"] = cost

    qi, qn = progress.get("queue_i"), progress.get("queue_n")
    if qi and qn and qi > 0 and qn >= qi:
        per_cell = cost / qi
        out["projected_usd"] = per_cell * qn
    return out


def _parse_progress(path: Path) -> dict[str, Any]:
    """Current cell + per-cell durations from progress.log (no full trial scan)."""
    out: dict[str, Any] = {
        "current": None,
        "queue_i": None,
        "queue_n": None,
        "cell_durations_s": [],
        "eta_s": None,
    }
    if not path.is_file():
        return out
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return out

    durations: list[float] = []
    current = None
    queue_i = queue_n = None
    for line in lines:
        md = _PROGRESS_DONE_RE.search(line)
        if md:
            durations.append(float(md.group("secs")))
            queue_i = int(md.group("i"))
            queue_n = int(md.group("n"))
            continue
        ms = _PROGRESS_SKIP_RE.search(line)
        if ms:
            queue_i = int(ms.group("i"))
            queue_n = int(ms.group("n"))
            continue
        mr = _PROGRESS_RUNNING_RE.search(line)
        if mr:
            queue_i = int(mr.group("i"))
            queue_n = int(mr.group("n"))
            current = mr.group("idx").strip()

    out["current"] = current
    out["queue_i"] = queue_i
    out["queue_n"] = queue_n
    out["cell_durations_s"] = durations[-20:]
    if durations and queue_i is not None and queue_n is not None and queue_i < queue_n:
        remaining = queue_n - queue_i
        # Prefer recent cells for ETA (last up to 10).
        window = durations[-10:]
        mean_s = sum(window) / len(window)
        out["eta_s"] = mean_s * remaining
    elif queue_i is not None and queue_n is not None and queue_i >= queue_n:
        out["eta_s"] = 0.0
    return out


def _index_from_stem(stem: str) -> tuple[int, ...] | None:
    if not stem.startswith("targeted-"):
        return None
    parts = stem.removeprefix("targeted-").split("-")
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return None


def _load_design(run_dir: Path) -> dict[str, Any] | None:
    path = Path(run_dir) / "design.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    indices = data.get("indices")
    if not isinstance(indices, list) or not indices:
        return None
    parsed = [tuple(int(x) for x in idx) for idx in indices]
    n = int(data.get("n") or (max(max(i) for i in parsed) + 1))
    ndim = len(parsed[0])
    design = np.zeros((n,) * ndim, dtype=bool)
    for idx in parsed:
        if len(idx) == ndim and all(0 <= v < n for v in idx):
            design[idx] = True
    return {
        "mode": data.get("mode"),
        "degree": data.get("degree"),
        "n": n,
        "ndim": ndim,
        "indices": parsed,
        "mask": design,
        "n_design": int(design.sum()),
    }


def _observed_from_cell_npzs(
    run_dir: Path,
    *,
    design: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build an observed mask from ``tmp/targeted-*.npz`` (live during a run).

    When ``design.json`` is present, only design cells count (orphan pilot caches ignored).
    """
    tmp = run_dir / "tmp"
    if not tmp.is_dir() and design is None:
        return None
    present: set[tuple[int, ...]] = set()
    if tmp.is_dir():
        for path in tmp.glob("targeted-*.npz"):
            idx = _index_from_stem(path.stem)
            if idx is not None:
                present.add(idx)

    if design is not None:
        n = int(design["n"])
        ndim = int(design["ndim"])
        leading = (n,) * ndim
        design_mask = np.asarray(design["mask"], dtype=bool)
        observed = np.zeros(leading, dtype=bool)
        for idx in design["indices"]:
            if idx in present:
                observed[idx] = True
        n_obs = int(observed.sum())
        n_design = int(design["n_design"])
        flat_obs = flat_des = None
        if int(np.prod(leading)) <= _MAX_HEATMAP_CELLS:
            flat_obs = np.asarray(observed, dtype=np.uint8).ravel().tolist()
            flat_des = np.asarray(design_mask, dtype=np.uint8).ravel().tolist()
        return {
            "exists": True,
            "shape": list(leading) + ["?"],
            "leading": list(leading),
            "n_observed": n_obs,
            "n_cells": n_design,
            "mtime": None,
            "observed": flat_obs,
            "design": flat_des,
            "ndim": ndim,
            "source": "design+cell_npz",
            "mode": design.get("mode"),
            "degree": design.get("degree"),
        }

    if not present:
        return None
    ndim = len(next(iter(present)))
    if any(len(i) != ndim for i in present):
        return None
    n = max(max(i) for i in present) + 1
    leading = (n,) * ndim
    observed = np.zeros(leading, dtype=bool)
    for idx in present:
        observed[idx] = True
    n_obs = int(observed.sum())
    n_cells = int(observed.size)
    flat = None
    if n_cells <= _MAX_HEATMAP_CELLS:
        flat = np.asarray(observed, dtype=np.uint8).ravel().tolist()
    return {
        "exists": True,
        "shape": list(leading) + ["?"],
        "leading": list(leading),
        "n_observed": n_obs,
        "n_cells": n_cells,
        "mtime": None,
        "observed": flat,
        "design": None,
        "ndim": ndim,
        "source": "cell_npz",
    }


def _targeted_status(run_dir: Path) -> dict[str, Any]:
    """Live design-aware coverage; falls back to cell npzs / rollup."""
    design = _load_design(run_dir)
    from_cells = _observed_from_cell_npzs(run_dir, design=design)
    if from_cells is not None and design is not None:
        return from_cells

    path = run_dir / "targeted.npz"
    from_rollup: dict[str, Any] | None = None
    if path.is_file():
        try:
            data = np.load(path, allow_pickle=True)
            counts = np.asarray(data["counts"])
            if "observed" in data.files:
                observed = np.asarray(data["observed"], dtype=bool)
                n_obs = int(observed.sum()) if observed.shape else int(bool(observed))
                n_cells = int(observed.size)
                leading = list(observed.shape) if observed.shape else []
            else:
                leading = list(counts.shape[:-1])
                n_obs = n_cells = int(np.prod(leading)) if leading else 1
                observed = np.ones(leading if leading else (), dtype=bool)

            from_rollup = {
                "exists": True,
                "shape": list(counts.shape),
                "leading": leading,
                "n_observed": n_obs,
                "n_cells": n_cells,
                "mtime": path.stat().st_mtime,
                "observed": None,
                "design": None,
                "ndim": len(leading),
                "source": "targeted.npz",
            }
            if n_cells <= _MAX_HEATMAP_CELLS:
                from_rollup["observed"] = (
                    np.asarray(observed, dtype=np.uint8).ravel().tolist()
                )
        except OSError:
            from_rollup = None

    if from_cells is None and from_rollup is None:
        return {"exists": False}
    if from_cells is None:
        return from_rollup  # type: ignore[return-value]
    if from_rollup is None:
        return from_cells
    if from_cells["n_observed"] >= from_rollup["n_observed"] and (
        len(from_cells["leading"]) != len(from_rollup["leading"])
        or from_cells["leading"] != from_rollup["leading"]
        or from_cells["n_observed"] > from_rollup["n_observed"]
    ):
        return from_cells
    return from_rollup


def _cell_cache_counts(run_dir: Path) -> dict[str, int]:
    tmp = run_dir / "tmp"
    if not tmp.is_dir():
        return {"n_npz": 0, "n_trial_dirs": 0}
    return {
        "n_npz": sum(1 for _ in tmp.glob("targeted-*.npz")),
        "n_trial_dirs": sum(1 for _ in tmp.glob("*-trials")),
    }


def collect_snapshot(run_dir: Path) -> dict[str, Any]:
    """Build a lean JSON-serializable status snapshot for ``run_dir``."""
    run_dir = Path(run_dir).resolve()
    usage = _parse_usage_log(run_dir / "usage.log")
    progress_info = _parse_progress(run_dir / "progress.log")
    progress_tail = _tail_lines(run_dir / "progress.log", 12)
    targeted = _targeted_status(run_dir)
    cells = _cell_cache_counts(run_dir)

    n_trials = usage["n_trials"]
    cache_pct = (100.0 * usage["n_cached"] / n_trials) if n_trials else None
    avg_lat = None
    if usage["latency_s"] is not None and usage["n_with_latency"]:
        avg_lat = usage["latency_s"] / usage["n_with_latency"]

    pass_pct = None
    if (
        progress_info.get("queue_i") is not None
        and progress_info.get("queue_n")
        and progress_info["queue_n"] > 0
    ):
        pass_pct = (
            100.0
            * min(progress_info["queue_i"], progress_info["queue_n"])
            / progress_info["queue_n"]
        )

    coverage_pct = None
    if targeted.get("exists") and targeted.get("n_cells"):
        coverage_pct = 100.0 * targeted["n_observed"] / targeted["n_cells"]

    cost = _estimate_cost(usage, run_dir, progress_info)
    progress_info["cells_cached"] = cells["n_npz"]

    return {
        "run_dir": str(run_dir),
        "ts": time.time(),
        "progress_tail": progress_tail,
        "progress": progress_info,
        "usage": usage,
        "avg_latency_s": avg_lat,
        "cache_pct": cache_pct,
        "pass_pct": pass_pct,
        "coverage_pct": coverage_pct,
        "cost": cost,
        "targeted": targeted,
        "cell_caches": cells,
    }


_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>LCV run watch</title>
<style>
  :root {
    --bg: #f7f4ef;
    --ink: #1c1917;
    --muted: #78716c;
    --card: #fffcf7;
    --line: #e7e0d5;
    --accent: #0f766e;
    --pending: #e7e0d5;
    --out: #f3efe8;
    --diag: #ded8cf;
    --warn: #b45309;
    --hot: #e11d48;
    --pad: clamp(0.4rem, 1.2vmin, 1rem);
    --gap: clamp(0.35rem, 0.9vmin, 0.6rem);
  }
  * { box-sizing: border-box; }
  html, body { height: 100%; }
  body {
    margin: 0;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    height: 100dvh;
    font: clamp(16px, 2.2vmin, 19px)/1.4 "IBM Plex Sans", "Segoe UI", sans-serif;
    color: var(--ink);
    background: var(--bg);
  }
  header {
    flex: 0 0 auto;
    padding: var(--pad) calc(var(--pad) * 1.4) calc(var(--pad) * 0.7);
    border-bottom: 1px solid var(--line);
    background: var(--card);
  }
  header h1 {
    margin: 0;
    font: 600 clamp(1.25rem, 3vmin, 1.55rem)/1.2 "IBM Plex Serif", Georgia, serif;
  }
  header p {
    margin: 0.2rem 0 0;
    color: var(--muted);
    font-size: 0.85em;
    word-break: break-all;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  main {
    flex: 1 1 0;
    min-height: 0;
    padding: var(--pad) calc(var(--pad) * 1.4);
    display: flex;
    flex-direction: column;
    gap: var(--gap);
    width: 100%;
  }
  .layout {
    flex: 1 1 0;
    min-height: 0;
    display: grid;
    grid-template-columns: 3fr 1fr;
    gap: var(--gap);
    align-items: stretch;
    width: 100%;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 8px;
    padding: clamp(0.35rem, 0.9vmin, 0.55rem) clamp(0.45rem, 1vmin, 0.7rem);
    min-width: 0;
    min-height: 0;
  }
  .card.coverage {
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .side {
    display: grid;
    grid-template-rows: repeat(4, minmax(0, 1fr));
    gap: var(--gap);
    min-height: 0;
    min-width: 0;
  }
  .side .card {
    display: flex;
    flex-direction: column;
    justify-content: center;
    overflow: hidden;
  }
  .card .head {
    display: flex; align-items: baseline; justify-content: space-between; gap: 0.5rem;
  }
  .card .label { color: var(--muted); font-size: 0.85em; text-transform: uppercase; letter-spacing: 0.05em; }
  .card .value {
    font-size: clamp(1.45rem, 3.6vmin, 1.9rem);
    font-weight: 650;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
  }
  .card .sub {
    color: var(--muted);
    font-size: 0.85em;
    margin-top: 0.1rem;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .card.coverage .label { flex: 0 0 auto; }
  .card.coverage .current {
    flex: 0 0 auto;
    font-size: 0.95em;
    font-variant-numeric: tabular-nums;
    margin: 0.1rem 0 0.3rem;
  }
  .ok { color: var(--accent); }
  .stale { color: var(--warn); }
  .bar {
    height: clamp(3px, 0.6vmin, 5px);
    background: var(--line);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 0.25rem;
    flex: 0 0 auto;
  }
  .bar > span { display: block; height: 100%; background: var(--accent); width: 0%; transition: width 0.3s ease; }
  .heat-wrap {
    flex: 1 1 0;
    min-height: 0;
    min-width: 0;
    container-type: size;
    display: grid;
    place-items: center;
  }
  .heat {
    display: grid;
    gap: 0;
    width: min(100cqw, 100cqh);
    height: min(100cqw, 100cqh);
    border: 1px solid var(--line);
    border-radius: 2px;
  }
  .heat .c { width: 100%; height: 100%; background: var(--out); }
  .heat .c.des { background: var(--pending); }
  .heat .c.on { background: var(--accent); }
  .heat .c.diag { background: var(--diag); }
  .heat .c.run { background: var(--hot); }
  .strip {
    display: flex;
    flex-wrap: nowrap;
    gap: 1px;
    width: min(100cqw, 100%);
    max-width: 100%;
    height: clamp(6px, 1.2vmin, 10px);
  }
  .strip .c { flex: 1 1 0; min-width: 0; height: 100%; border-radius: 1px; background: var(--out); }
  .strip .c.des { background: var(--pending); }
  .strip .c.on { background: var(--accent); }
  .strip .c.run { background: var(--hot); }
  sparkline {
    display: block;
    width: 100%;
    flex: 1 1 0;
    min-height: 0;
    height: clamp(18px, 4vmin, 28px);
    margin-top: 0.15rem;
  }
  sparkline svg { width: 100%; height: 100%; display: block; }
  details.card {
    flex: 0 0 auto;
    max-height: 28%;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  details.card[open] { min-height: 0; }
  details.card summary {
    cursor: pointer; font-weight: 600; font-size: 0.9em; list-style: none; flex: 0 0 auto;
  }
  details.card summary::-webkit-details-marker { display: none; }
  details.card summary::before { content: "▸ "; color: var(--muted); }
  details.card[open] summary::before { content: "▾ "; }
  pre {
    margin: 0.3rem 0 0;
    flex: 1 1 0;
    min-height: 0;
    overflow: auto;
    background: #1c1917; color: #e7e5e4; border-radius: 8px;
    padding: 0.4rem 0.55rem;
    font: clamp(13px, 1.6vmin, 15px)/1.4 ui-monospace, SFMono-Regular, Menlo, monospace;
  }
</style>
</head>
<body>
<header>
  <h1>LCV estimate watch</h1>
  <p id="path">…</p>
</header>
<main>
  <section class="layout" id="stats"></section>
  <details class="card">
    <summary>Progress log</summary>
    <pre id="progress"></pre>
  </details>
</main>
<script>
const INTERVAL_MS = __INTERVAL_MS__;
const fmt = (x, d=1) => x == null || Number.isNaN(x) ? "—" : Number(x).toLocaleString(undefined, {maximumFractionDigits: d});
const fmtInt = (x) => x == null ? "—" : Number(x).toLocaleString();
const fmtDur = (s) => {
  if (s == null || Number.isNaN(s)) return "—";
  if (s < 60) return fmt(s, 0) + "s";
  if (s < 3600) return fmt(s / 60, 1) + "m";
  return fmt(s / 3600, 1) + "h";
};
const fmtUsd = (x) => {
  if (x == null || Number.isNaN(x)) return "—";
  if (x < 0.01) return "$" + x.toFixed(3);
  if (x < 10) return "$" + x.toFixed(2);
  return "$" + x.toLocaleString(undefined, {maximumFractionDigits: 2});
};

function parseIdx(s) {
  if (!s) return null;
  const m = s.match(/\(([^)]+)\)/) || s.match(/(\d+(?:\s*,\s*\d+)*)/);
  if (!m) return null;
  return m[1].split(",").map(x => parseInt(x.trim(), 10));
}

function renderSpark(latencies, cached) {
  const vals = (latencies || []).map(v => Number.isFinite(v) ? v : null);
  const w = 200, h = 26, pad = 1;
  if (!vals.length) {
    return `<sparkline><svg viewBox="0 0 ${w} ${h}"><text x="2" y="17" fill="#78716c" font-size="10">no latency yet</text></svg></sparkline>`;
  }
  const finite = vals.filter(v => v != null);
  const lo = Math.min(...finite), hi = Math.max(...finite);
  const span = Math.max(hi - lo, 1e-6);
  const n = vals.length;
  const pts = vals.map((v, i) => {
    const x = pad + (n === 1 ? w/2 : i * (w - 2*pad) / (n - 1));
    if (v == null) return null;
    const y = h - pad - ((v - lo) / span) * (h - 2*pad);
    return [x, y, cached && cached[i]];
  });
  let d = "";
  pts.forEach((p, i) => {
    if (!p) return;
    d += (d && pts[i-1] ? "L" : "M") + p[0].toFixed(1) + " " + p[1].toFixed(1) + " ";
  });
  const dots = pts.map(p => p ? `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="1.2" fill="${p[2] ? "#a8a29e" : "#0f766e"}"/>` : "").join("");
  return `<sparkline><svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><path d="${d}" fill="none" stroke="#0f766e" stroke-width="1.4"/>${dots}</svg></sparkline>`;
}

function renderHeat(tgt, currentIdx) {
  if (!tgt || !tgt.exists || !tgt.observed || !(tgt.leading || []).length) {
    return `<div class="sub stale">no tensor yet</div>`;
  }
  const flat = tgt.observed;
  const design = tgt.design;
  const leading = tgt.leading;
  const isRun = (coords) => currentIdx && coords.length === currentIdx.length && coords.every((v, i) => v === currentIdx[i]);

  if (leading.length === 1) {
    const n = leading[0];
    let html = `<div class="strip">`;
    for (let i = 0; i < n; i++) {
      const inDes = !design || design[i];
      const cls = isRun([i]) ? "run" : (flat[i] ? "on" : (inDes ? "des" : ""));
      html += `<div class="c ${cls}" title="${i}"></div>`;
    }
    html += `</div>`;
    return `<div class="heat-wrap">${html}</div>`;
  }
  if (leading.length === 2) {
    const [nr, nc] = leading;
    let html = `<div class="heat" style="grid-template-columns:repeat(${nc}, minmax(0, 1fr))">`;
    for (let i = 0; i < nr; i++) {
      for (let j = 0; j < nc; j++) {
        const k = i * nc + j;
        if (i === j) { html += `<div class="c diag" title="(${i},${j})"></div>`; continue; }
        const inDes = !design || design[k];
        const cls = isRun([i, j]) ? "run" : (flat[k] ? "on" : (inDes ? "des" : ""));
        html += `<div class="c ${cls}" title="(${i},${j})"></div>`;
      }
    }
    html += `</div>`;
    return `<div class="heat-wrap">${html}</div>`;
  }
  return "";
}

async function tick() {
  const res = await fetch("/api/snapshot");
  const s = await res.json();
  document.getElementById("path").textContent = s.run_dir + "  ·  " + new Date(s.ts * 1000).toLocaleTimeString();

  const u = s.usage || {};
  const p = s.progress || {};
  const tgt = s.targeted || {};
  const passPct = s.pass_pct;
  const cost = s.cost || {};
  const curIdx = parseIdx(p.current);
  const heat = renderHeat(tgt, curIdx);
  const designNote = tgt.degree != null ? `${tgt.degree}-reg` : (tgt.mode || "");
  const current = p.current
    || (p.queue_i != null && p.queue_n != null && p.queue_i >= p.queue_n ? "done" : "—");
  const passSub = p.queue_n != null
    ? `${fmtInt(p.queue_i)} / ${fmtInt(p.queue_n)}`
    : "waiting";
  const costSub = [
    cost.projected_usd != null ? `proj ${fmtUsd(cost.projected_usd)}` : null,
    cost.prompt_tokens != null ? `${fmtInt(cost.prompt_tokens)} in / ${fmtInt(cost.completion_tokens)} out` : null,
  ].filter(Boolean).join(" · ");

  document.getElementById("stats").innerHTML = `
    <div class="card coverage">
      <div class="label">Coverage${designNote ? " · " + designNote : ""}</div>
      <div class="current">current group <strong class="ok">${current}</strong></div>
      ${heat}
    </div>
    <div class="side">
      <div class="card">
        <div class="head"><div class="label">Progress</div><div class="value">${passPct == null ? "—" : fmt(passPct, 1) + "%"}</div></div>
        <div class="sub">${passSub}</div>
        <div class="bar"><span style="width:${Number(passPct || 0).toFixed(1)}%"></span></div>
      </div>
      <div class="card">
        <div class="head"><div class="label">ETA</div><div class="value">${fmtDur(p.eta_s)}</div></div>
        <div class="sub">${p.cell_durations_s && p.cell_durations_s.length
          ? `avg cell ${fmt(p.cell_durations_s.slice(-10).reduce((a,b)=>a+b,0)/Math.min(10,p.cell_durations_s.length), 1)}s`
          : "—"}</div>
      </div>
      <div class="card">
        <div class="head"><div class="label">Cost</div><div class="value">${fmtUsd(cost.cost_usd)}</div></div>
        <div class="sub">${costSub || cost.note || "—"}</div>
      </div>
      <div class="card">
        <div class="head"><div class="label">Latency</div><div class="value">${s.avg_latency_s == null ? "—" : fmt(s.avg_latency_s, 2) + "s"}</div></div>
        <div class="sub">${fmtInt(u.n_trials)} trials · cache ${s.cache_pct == null ? "—" : fmt(s.cache_pct, 0) + "%"}</div>
        ${renderSpark(u.latencies, u.cached_flags)}
      </div>
    </div>`;

  document.getElementById("progress").textContent = (s.progress_tail || []).join("\n") || "(no progress.log yet)";
}

tick();
setInterval(tick, INTERVAL_MS);
</script>
</body>
</html>
"""


def _make_handler(run_dir: Path, interval_ms: int):
    html = _HTML.replace("__INTERVAL_MS__", str(interval_ms))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                body = html.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/snapshot":
                payload = json.dumps(collect_snapshot(run_dir)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_error(404)

    return Handler


def find_free_port(preferred: int = 8765, *, host: str = "127.0.0.1", tries: int = 40) -> int:
    """Return ``preferred`` if bindable, else next free port in ``[preferred, preferred+tries)``."""
    import socket

    for port in range(preferred, preferred + max(1, tries)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port in [{preferred}, {preferred + tries})")


def start_watch(
    run_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    interval: float = 1.0,
    open_browser: bool = False,
) -> dict[str, Any]:
    """Start the HTML watcher in a daemon thread.

    Returns ``{url, port, host, run_dir, httpd}``. ``port=None`` picks the first
    free port at/after 8765. In IPython/Jupyter, displays a clickable link.
    """
    import threading

    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    bound = find_free_port(8765 if port is None else int(port), host=host)
    interval_ms = max(250, int(interval * 1000))
    handler = _make_handler(run_dir, interval_ms)
    httpd = ThreadingHTTPServer((host, bound), handler)
    url = f"http://{host}:{bound}/"

    def _run() -> None:
        try:
            httpd.serve_forever()
        finally:
            httpd.server_close()

    threading.Thread(target=_run, name=f"lcv-watch-{bound}", daemon=True).start()

    if open_browser:
        import webbrowser

        webbrowser.open(url)

    try:
        from IPython import get_ipython
        from IPython.display import HTML, display

        in_ipython = get_ipython() is not None  # importable isn't enough: a terminal run prints the object repr
    except ImportError:
        in_ipython = False

    if in_ipython:
        display(
            HTML(
                f'<p style="font:14px/1.4 system-ui,sans-serif">'
                f'LCV run watch → <a href="{url}" target="_blank" rel="noopener">{url}</a>'
                f'<br/><span style="color:#78716c;font-size:12px">{run_dir}</span></p>'
            )
        )
    else:
        print(f"LCV run watch → {url}")
        print(f"  ({run_dir})")

    return {"url": url, "port": bound, "host": host, "run_dir": run_dir, "httpd": httpd}


def serve(
    run_dir: Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    interval: float = 1.0,
) -> None:
    """Serve a live HTML dashboard for ``run_dir`` (blocking)."""
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory not found: {run_dir}")
    bound = find_free_port(port, host=host)
    interval_ms = max(250, int(interval * 1000))
    handler = _make_handler(run_dir, interval_ms)
    httpd = ThreadingHTTPServer((host, bound), handler)
    print(f"Watching {run_dir}")
    print(f"Open http://{host}:{bound}/  (poll every {interval:g}s)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Live HTML watcher for an LCV estimate run directory")
    p.add_argument("run_dir", type=Path, help="estimate_policies output_dir (contains progress.log / tmp / …)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--interval", type=float, default=1.0, help="browser poll interval in seconds")
    args = p.parse_args(argv)
    serve(args.run_dir, host=args.host, port=args.port, interval=args.interval)


if __name__ == "__main__":
    main()
