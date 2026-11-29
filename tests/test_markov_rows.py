import math
from functools import lru_cache

import pytest

from qwixx_ai.markov_rows import expected_rolls, race_gain


@lru_cache(None)
def exhaustive(marks, last):
    """Independent oracle enumerating every nonempty acceptance subset."""
    if marks >= 5:
        return 0.0
    if marks + 9 - last < 5:
        return math.inf
    choices = [(sum(a + b == p + 2 for a in range(1, 7)
                    for b in range(1, 7)), exhaustive(marks + 1, p))
               for p in range(last + 1, 10)
               if marks + 1 + 9 - p >= 5]
    values = []
    for mask in range(1, 1 << len(choices)):
        selected = [pair for i, pair in enumerate(choices) if mask & (1 << i)]
        values.append((36 + sum(w * t for w, t in selected))
                      / sum(w for w, _ in selected))
    return min(values)


def test_all_states_against_exhaustive_oracle():
    assert expected_rolls(0, -1) == pytest.approx(exhaustive(0, -1))
    for last in range(10):
        for marks in range(1, last + 2):
            assert expected_rolls(marks, last) == pytest.approx(exhaustive(marks, last))


@pytest.mark.parametrize("marks,last,value", [
    (1, 5, 46.2), (2, 6, 39.0), (3, 7, 30.0), (4, 8, 18.0),
])
def test_matching_reference_values(marks, last, value):
    assert expected_rolls(marks, last) == pytest.approx(value, abs=0.1)


def test_boundaries():
    # Exact optimal acceptance differs from the presentation's reported
    # opening 26.2; the exhaustive oracle verifies the model independently.
    assert expected_rolls(0, -1) == pytest.approx(22.379127705627706)
    assert expected_rolls(5, 4) == 0
    assert math.isinf(expected_rolls(1, 8))
    assert race_gain(1, 8, 9) == 0
    assert race_gain(0, -1, 5) < 0
    assert race_gain(0, -1, 0) > 0
    assert race_gain(0, -1, 9) == -math.inf


@pytest.mark.parametrize("marks,last", [(-1, -1), (0, 0), (2, 0), (1, 10)])
def test_invalid_state(marks, last):
    with pytest.raises(ValueError):
        expected_rolls(marks, last)


def test_invalid_move():
    with pytest.raises(ValueError):
        race_gain(1, 2, 2)
