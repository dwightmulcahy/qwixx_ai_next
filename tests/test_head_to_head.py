import pytest

from qwixx_ai.head_to_head import paired_head_to_head
from qwixx_ai.heuristic_v2 import heuristic_v2


def test_identical_policies():
    result = paired_head_to_head(heuristic_v2, heuristic_v2, rounds=8, seed=123)
    assert result["win_share"] == 0.5
    assert result["mean_score_margin"] == 0
    assert sum(result["by_seat"]) == 1
    assert result["games"] == 16
    assert result["ci_low"] <= 0.5 <= result["ci_high"]
    assert not result["strength_gate"]


def test_reproducible():
    def passing(game):
        return None

    args = dict(rounds=8, seed=456)
    first = paired_head_to_head(heuristic_v2, passing, **args)
    assert first == paired_head_to_head(heuristic_v2, passing, **args)
    assert first["win_share"] > 0.5


@pytest.mark.parametrize("rounds,confidence", [(1, .95), (2, 0), (2, 1)])
def test_invalid(rounds, confidence):
    with pytest.raises(ValueError):
        paired_head_to_head(heuristic_v2, heuristic_v2, rounds=rounds,
                            seed=1, confidence=confidence)


def test_illegal_action():
    with pytest.raises(ValueError):
        paired_head_to_head(lambda game: (0, 99, False), heuristic_v2,
                            rounds=2, seed=1)
