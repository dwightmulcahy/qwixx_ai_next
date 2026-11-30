from qwixx_ai.core import Board, Game
from qwixx_ai.opponent_features import (
    denial_bounds, opponent_features, row_features,
)


def test_row_bounds():
    board = Board()
    assert row_features(board, 0, set()).maximum_gain == 78
    board.rows[0] = [10]
    row = row_features(board, 0, set())
    assert not row.can_ever_lock
    assert row.remaining == 1
    assert row.maximum_gain == 2
    assert row_features(board, 0, {0}).maximum_gain == 0
    board.rows[2] = [12, 11, 10, 9, 8]
    row = row_features(board, 2, set())
    assert row.lockable and row.can_ever_lock
    assert row.maximum_gain == 63


def test_simultaneous_denial():
    game = Game(3, seed=1)
    game.dice = (6, 6, 1, 1, 1, 1)
    game.boards[1].rows[0] = [2, 3, 4, 5, 6]
    assert set(opponent_features(game)) == {1, 2}
    assert denial_bounds(game, 0) == {1: 50, 2: 78}
    game.phase = game.n
    assert denial_bounds(game, 0) == {1: 63, 2: 78}
    game.locks.add(0)
    assert denial_bounds(game, 0) == {1: 0, 2: 0}
