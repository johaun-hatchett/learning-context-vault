import json
import numpy as np
from functools import lru_cache
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Literal, Tuple

from ..._paths import asset_path


DATA_DIR = asset_path("mslq")


MSLQConstruct = Literal["intrinsic_goal_orientation", "extrinsic_goal_orientation", "task_value", "control_beliefs", "self_efficacy", "test_anxiety", "rehearsal", "elaboration", "organization", "critical_thinking", "self_regulation", "time_study_environment", "effort_regulation", "peer_learning", "help_seeking"]

CONSTRUCTS = [
    "intrinsic_goal_orientation",
    "extrinsic_goal_orientation",
    "task_value",
    "control_beliefs",
    "self_efficacy",
    "test_anxiety",
    "rehearsal",
    "elaboration",
    "organization",
    "critical_thinking",
    "self_regulation",
    "time_study_environment",
    "effort_regulation",
    "peer_learning",
    "help_seeking",
]


@lru_cache(maxsize=1)
def _load_items() -> tuple:
    path = DATA_DIR / "questionnaire.jsonl"
    return tuple(ItemStats(**json.loads(line)) for line in path.read_text().splitlines())


@lru_cache(maxsize=1)
def _load_constructs() -> tuple:
    path = DATA_DIR / "constructs.jsonl"
    return tuple(json.loads(line) for line in path.read_text().splitlines())


@dataclass(frozen=True)
class ItemStats:
    number: int
    text: str
    construct: MSLQConstruct
    factor_loading: float
    reverse_scored: bool = False

    def __repr__(self) -> str:
        # Pretty print the properties for debugging/readability
        text = self.text[:50] + "..." if len(self.text) > 50 else self.text
        return (
            f"ItemStats(\n"
            f"  number={self.number},\n"
            f"  text={text!r},\n"
            f"  construct={self.construct},\n"
            f"  factor_loading={self.factor_loading},\n"
            f"  reverse_scored={self.reverse_scored}\n"
            f")"
        )


@dataclass(frozen=True)
class ConstructStats:
    construct: MSLQConstruct
    mean: float
    std: float
    alpha: float
    correlations: Dict[MSLQConstruct, float]

    def __repr__(self) -> str:
        # pretty print the correlations
        correlations = (
            "{\n" +
            "\n".join([f"    {construct:<26} {correlation:>5.2f}" for construct, correlation in self.correlations.items()]) +
            "\n  }"
        )
        return (
            f"ConstructStats(\n"
            f"  construct={self.construct},\n"
            f"  mean={self.mean},\n"
            f"  std={self.std},\n"
            f"  alpha={self.alpha},\n"
            f"  correlations={correlations}\n"
            f")"
        )


class MSLQ:
    def __init__(self):
        self.items = ItemData()
        self.constructs = ConstructData()


class ConstructData:
    def __init__(self):
        self._rows = self._load()

        self._names = None
        self._means = None
        self._stds = None
        self._alphas = None
        self._correlations = None

    def __iter__(self) -> Iterator[MSLQConstruct]:
        return iter(self._rows)

    def __repr__(self) -> str:
        return f"ConstructData()"

    def __getitem__(self, key: MSLQConstruct) -> ConstructStats:
        return self.get(key)

    def _load(self) -> List[Dict[str, Any]]:
        return list(_load_constructs())

    @property
    def names(self) -> List[MSLQConstruct]:
        if self._names is None:
            self._names = [row["construct"] for row in self]
        return self._names

    @property
    def means(self) -> np.ndarray:
        if self._means is None:
            self._means = np.array([row["mean"] for row in self])
        return self._means

    @property
    def stds(self) -> np.ndarray:
        if self._stds is None:
            self._stds = np.array([row["std"] for row in self])
        return self._stds

    @property
    def alphas(self) -> np.ndarray:
        if self._alphas is None:
            self._alphas = np.array([row["alpha"] for row in self])
        return self._alphas

    @property
    def correlations(self) -> np.ndarray:
        if self._correlations is None:

            construct2idx = {construct: i for i, construct in enumerate(self.names)}
            correlations = np.zeros((len(self.names), len(self.names)))

            for i, item in enumerate(self):
                for construct, correlation in item["correlations"].items():
                    j = construct2idx[construct]
                    correlations[i, j] = correlation
                    correlations[j, i] = correlation

            # set the diagonal to 1
            np.fill_diagonal(correlations, 1)

            self._correlations = correlations

        return self._correlations

    def get(self, construct: MSLQConstruct) -> ConstructStats:
        for row in self:
            if row["construct"] == construct:
                return ConstructStats(**row)


class ItemData:
    def __init__(self):
        self._rows = self._load()

    def __iter__(self) -> Iterator[ItemStats]:
        return iter(self._rows)

    def __repr__(self) -> str:
        return f"ItemData()"

    def _load(self) -> List[ItemStats]:
        return list(_load_items())

    def get(self, number: int) -> ItemStats:
        return self._rows[number-1]

    def all(self) -> Iterator[ItemStats]:
        return iter(self._rows)

    def by_construct(self) -> List[Tuple[MSLQConstruct, List[ItemStats]]]:
        grouped = defaultdict[MSLQConstruct, List[ItemStats]](list)

        for item in self.all():
            grouped[item.construct].append(item)

        return list((construct, grouped[construct]) for construct in CONSTRUCTS)
