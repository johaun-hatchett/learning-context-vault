import pytest

from lcv.experimental.ranking import Rankings, fit, parse_ranking


def test_parse_ranking_handles_ties_numbering_spelling_and_rejects_bad_replies():
    shown = ["Worked Examples", "Retrieval Practice", "Clear Structure and Presentation", "Spacing"]
    reply = "1. **Worked Examples**\n2. retrieval practice = Clear Structure & Presentation\n- Spacing"
    assert parse_ranking(reply, shown) == [[shown[0]], [shown[1], shown[2]], [shown[3]]]
    with pytest.raises(ValueError):
        parse_ranking("1. Worked Examples\n2. Spacing", shown)
    assert parse_ranking(" = ".join(shown), shown) == [shown]


def test_fit_recovers_a_clear_order():
    tiers = [[[0], [1], [2], [3]]] * 30 + [[[1], [0], [2], [3]]] * 10
    scores = fit(Rankings(tiers, n_breaks=1))
    assert scores[0] > scores[1] > scores[2] > scores[3]
