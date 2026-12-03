from unittest.mock import patch

import pytest

from qwixx_ai.controlled_strategy import paired_compare


def test_two_player_paired_seats_and_seeds():
    candidate, reference, opponent = object(), object(), object()
    calls = []

    def play(agents, seed):
        calls.append((tuple(agents), seed))
        return [10 if a is candidate else 0 for a in agents], [
            float(a is candidate) for a in agents
        ]

    with patch("qwixx_ai.controlled_strategy.play", side_effect=play):
        result = paired_compare(candidate, reference, [opponent], rounds=2, seed=42)
    assert result["games_per_policy"] == 4
    assert result["paired_advantage"] == 1
    assert result["advantage_ci_low"] == result["advantage_ci_high"] == 1
    assert calls[:4] == [
        ((candidate, opponent), 42), ((reference, opponent), 42),
        ((opponent, candidate), 42), ((opponent, reference), 42),
    ]
    assert [seed for _, seed in calls] == [42] * 4 + [43] * 4


@pytest.mark.parametrize("opponents", [[], [None] * 4])
def test_invalid_lineup(opponents):
    with pytest.raises(ValueError):
        paired_compare(None, None, opponents)
