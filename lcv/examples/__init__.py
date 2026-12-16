"""Offline examples: load precomputed demo artifacts (no API keys)."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from functools import lru_cache
from typing import Any

import numpy as np

from .._paths import asset_path
from ..context.characteristics import Characteristic
from ..context.core import Learner, LearningContext
from ..estimate.tensor import CountTensor, PolicyTensor, all_observed
from ..profiles import mslq
from ..profiles.mslq import MSLQ

EXAMPLE_NAMES = (
    "learner-context",
    "differentiated-instruction",
    "characteristic-ablation",
)


class Example(Mapping[str, Any]):
    """Thin dict-like wrapper around a loaded offline example pack.

    Prints like a Hugging Face dataset summary: name, description, and keys.
    """

    def __init__(self, name: str, data: Mapping[str, Any]) -> None:
        self._name = name
        self._data = dict(data)
        meta = self._data.get("meta") or {}
        self._description = str(meta.get("description") or "")

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return self._description

    @property
    def meta(self) -> dict[str, Any]:
        return dict(self._data.get("meta") or {})

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def to_dict(self) -> dict[str, Any]:
        return dict(self._data)

    def __repr__(self) -> str:
        type_lines = []
        for key in self._data:
            if key == "meta":
                continue
            val = self._data[key]
            type_lines.append(f"    {key}: {_summarize_value(val)}")
        desc = self._description.strip() or "(no description)"
        body = "\n".join(type_lines) if type_lines else "    (empty)"
        return (
            f"Example({self._name!r})\n"
            f"  description: {desc}\n"
            f"  features:\n{body}"
        )


def _summarize_value(val: Any) -> str:
    if isinstance(val, (CountTensor, PolicyTensor)):
        return f"{type(val).__name__}(shape={val.shape})"
    if isinstance(val, LearningContext):
        return f"LearningContext(n_characteristics={len(val.characteristics)})"
    if isinstance(val, Learner):
        return f"Learner(name={val.name!r}, n_characteristics={len(val.characteristics)})"
    if isinstance(val, list):
        if not val:
            return "list[]"
        inner = type(val[0]).__name__
        return f"list[{inner}] (n={len(val)})"
    if isinstance(val, dict):
        return f"dict (n={len(val)})"
    if isinstance(val, str):
        preview = val if len(val) <= 60 else val[:57] + "..."
        return f"str ({preview!r})"
    return type(val).__name__


def _examples_path(*parts: str):
    return asset_path("examples", *parts)


def _load_tensor(path) -> CountTensor:
    data = np.load(path, allow_pickle=True)
    counts = np.asarray(data["counts"])
    support = np.asarray(data["support"])
    if "observed" in data.files:
        observed = np.asarray(data["observed"])
    else:
        observed = all_observed(counts.shape[:-1])
    return CountTensor(counts=counts, support=support, observed=observed)


def _load_contexts_jsonl(path) -> list[LearningContext]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    out: list[LearningContext] = []
    for row in rows:
        chars = [Characteristic(**c) for c in row["characteristics"]]
        out.append(LearningContext(chars, row["objective"]))
    return out


@lru_cache(maxsize=1)
def _load_learner_context() -> dict[str, Any]:
    root = _examples_path("learner-context")
    profile = json.loads((root / "profile.json").read_text())
    names = MSLQ().constructs.names
    z = mslq.encode(np.array([profile[name] for name in names]))
    rows = (
        json.loads(line)
        for line in (root / "mslq-characteristics.jsonl").read_text().splitlines()
        if line.strip()
    )
    characteristics = [
        Characteristic(construct=row["label"], observation=row["observation"]) for row in rows
    ]
    learner = Learner(name="Demo Learner", embedding=z, characteristics=characteristics)
    objective = (root / "learning-objective.txt").read_text().strip()
    context = LearningContext.from_learner(
        learner,
        objective,
        select=lambda embedding: mslq.select_top_k(embedding, k=5),
        construct_order=mslq.construct_names(),
    )
    return {
        "learner": learner,
        "objective": objective,
        "context": context,
        "meta": json.loads((root / "meta.json").read_text()),
    }


@lru_cache(maxsize=1)
def _load_differentiated_instruction() -> dict[str, Any]:
    root = _examples_path("differentiated-instruction")
    return {
        "contexts": _load_contexts_jsonl(root / "contexts.jsonl"),
        "baseline": _load_tensor(root / "baseline.npz"),
        "targeted": _load_tensor(root / "targeted.npz"),
        "meta": json.loads((root / "meta.json").read_text()),
    }


@lru_cache(maxsize=1)
def _load_characteristic_ablation() -> dict[str, Any]:
    root = _examples_path("characteristic-ablation")
    ctx_data = json.loads((root / "context.json").read_text())
    context = LearningContext(
        [Characteristic(**c) for c in ctx_data["characteristics"]],
        ctx_data["objective"],
    )
    labels = json.loads((root / "ablation_labels.json").read_text())
    ablations_tensor = _load_tensor(root / "ablations.npz")
    ablations = {
        label: CountTensor(
            counts=ablations_tensor.counts[i],
            support=ablations_tensor.support,
            observed=all_observed(()),
        )
        for i, label in enumerate(labels)
    }
    return {
        "context": context,
        "baseline": _load_tensor(root / "baseline.npz"),
        "ablations": ablations,
        "meta": json.loads((root / "meta.json").read_text()),
    }


_LOADERS = {
    "learner-context": _load_learner_context,
    "differentiated-instruction": _load_differentiated_instruction,
    "characteristic-ablation": _load_characteristic_ablation,
}


def load_example(name: str) -> Example:
    """Load a named offline example pack.

    Returns an :class:`Example` (dict-like) with a readable ``repr`` showing the
    pack name, description, and feature keys.

    Available names
    ---------------
    ``learner-context``
        One bundled MSLQ learner and distinguishing-characteristic context.
        Keys: ``learner``, ``objective``, ``context``, ``meta``.

    ``differentiated-instruction``
        Generic baseline vs learner-targeted policies over 50 contexts.
        Keys: ``contexts``, ``baseline``, ``targeted``, ``meta``.

    ``characteristic-ablation``
        Leave-one-out characteristic ablation for one full context.
        Keys: ``context``, ``baseline``, ``ablations``, ``meta``.
    """
    if name not in _LOADERS:
        known = ", ".join(EXAMPLE_NAMES)
        raise ValueError(f"Unknown example {name!r}. Expected one of: {known}")
    return Example(name, _LOADERS[name]())


def load_learner() -> Learner:
    return load_example("learner-context")["learner"]


def load_objective() -> str:
    return load_example("learner-context")["objective"]


def load_context(*, k: int = 5) -> LearningContext:
    if k != 5:
        ex = load_example("learner-context")
        return LearningContext.from_learner(
            ex["learner"],
            ex["objective"],
            select=lambda embedding: mslq.select_top_k(embedding, k=k),
            construct_order=mslq.construct_names(),
        )
    return load_example("learner-context")["context"]


__all__ = [
    "EXAMPLE_NAMES",
    "Example",
    "load_example",
    "load_learner",
    "load_objective",
    "load_context",
]
