"""parse_ranked_strategies: numbered lists as before, plus strict unnumbered lists."""

from __future__ import annotations

import pytest

from lcv.data import load_instructional_strategies
from lcv.estimate.trials import parse_ranked_strategies

STRATEGIES = load_instructional_strategies()
FIVE = ["Worked Examples", "Explicit Instruction", "Guided Practice", "Immediate Feedback", "Error Analysis"]


def test_numbered_list_unchanged():
    text = "\n".join(f"{i}. {s}" for i, s in enumerate(FIVE, 1))
    assert parse_ranked_strategies(text) == FIVE
    assert parse_ranked_strategies(text, STRATEGIES) == FIVE


def test_numbered_list_sorted_by_number_and_ignores_prose():
    text = "Top 5:\n2. Explicit Instruction\n1. Worked Examples\n3. Guided Practice\n4. Immediate Feedback\n5. Error Analysis"
    assert parse_ranked_strategies(text, STRATEGIES) == FIVE


@pytest.mark.parametrize(
    "text",
    [
        "\n".join(FIVE),
        "\n\n".join(FIVE) + "\n",
        "  " + "  \n  ".join(FIVE) + "  ",
        "\n".join(f"- {s}" for s in FIVE),
        "\n".join(f"* {s}" for s in FIVE),
        "\n".join(f"• {s}" for s in FIVE),
    ],
)
def test_unnumbered_list_of_exact_names(text):
    assert parse_ranked_strategies(text, STRATEGIES) == FIVE


@pytest.mark.parametrize(
    "text",
    [
        # prose before the names
        "Learner 1 is curious and prefers difficult material.\n\n" + "\n".join(FIVE),
        "Prioritized strategies:\n" + "\n".join(FIVE),
        # names that aren't exact
        "\n".join(f"**{s}**" for s in FIVE),
        "\n".join(s.lower() for s in FIVE),
        "\n".join(FIVE[:4] + ["Error Analysis."]),
        "\n".join(FIVE[:4] + ["Spaced Repetition Flashcards"]),
        "",
        "   \n  ",
    ],
)
def test_unnumbered_list_with_anything_else_is_rejected(text):
    assert parse_ranked_strategies(text, STRATEGIES) == []


def test_index_numbers_never_yield_strategies():
    # the old digit fallback still returns these, unchanged; validation then rejects them
    assert not set(parse_ranked_strategies("3\n7\n1\n14\n20", STRATEGIES)) & set(STRATEGIES)


def test_unnumbered_without_catalog_keeps_old_behavior():
    assert parse_ranked_strategies("\n".join(FIVE)) == []


def test_unnumbered_duplicates_survive_parse_for_validation_to_reject():
    text = "\n".join(FIVE[:4] + [FIVE[0]])
    assert parse_ranked_strategies(text, STRATEGIES) == FIVE[:4] + [FIVE[0]]
