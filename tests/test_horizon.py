from itertools import product

import pytest

from qwixx_ai.core import Board
from qwixx_ai.horizon import forced_penalty_probability, row_value


def test_row_value():
    assert row_value(0, -1, 0) == 0
    assert row_value(0, -1, 1) == pytest.approx(35 / 36)
    assert row_value(4, 9, 10) == 0
    assert row_value(5, 9, 1) == pytest.approx(13 / 36)
    assert row_value(5, 9, 2) == pytest.approx(13 * (1 - (35 / 36)**2))
    assert row_value(0, -1, 3) > row_value(0, -1, 2)


@pytest.mark.parametrize("args", [(-1, -1, 0), (0, 0, 1), (2, 0, 1),
                                  (0, -1, 65), (1, 10, 1)])
def test_invalid(args):
    with pytest.raises(ValueError):
        row_value(*args)


@pytest.mark.parametrize("rows,locks", [
    ([[], [], [], []], set()),
    ([[2, 4, 6, 8, 10], [9], [4], [3]], {1}),
    ([[11], [11], [3], [3]], set()),
    ([[], [], [], []], {0, 1, 2, 3}),
])
def test_penalty_exact(rows, locks):
    board = Board(rows=rows)
    colors = set(range(4)) - locks
    misses = 0
    for dice in product(range(1, 7), repeat=6):
        a, b = dice[:2]
        misses += not any(
            board.can(c, n, locks)
            for c in colors
            for n in (a + b, a + dice[c + 2], b + dice[c + 2])
        )
    assert forced_penalty_probability(board, locks) == pytest.approx(misses / 6**6)
