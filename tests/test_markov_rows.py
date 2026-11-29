import math

import pytest

from qwixx_ai.markov_rows import expected_rolls, race_gain


@pytest.mark.parametrize("marks,last,value", [
    (0, -1, 26.2), (1, 0, 17.7), (1, 5, 46.2),
    (2, 6, 39.0), (3, 7, 30.0), (4, 8, 18.0),
])
def test_published_values(marks, last, value):
    assert expected_rolls(marks, last) == pytest.approx(value, abs=0.1)


def test_boundaries():
    assert expected_rolls(5, 4) == 0
    assert math.isinf(expected_rolls(1, 8))
    assert race_gain(1, 8, 9) == 0
    assert race_gain(0, -1, 5) < 0
    assert race_gain(0, -1, 3) > 0
    assert race_gain(0, -1, 9) == -math.inf


@pytest.mark.parametrize("marks,last", [(-1, -1), (0, 0), (2, 0), (1, 10)])
def test_invalid_state(marks, last):
    with pytest.raises(ValueError):
        expected_rolls(marks, last)


def test_invalid_move():
    with pytest.raises(ValueError):
        race_gain(1, 2, 2)
