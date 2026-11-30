import pytest

from qwixx_ai.core import Game
from qwixx_ai.joint_turn import joint_options


def test_white_can_block_better_color():
    game = Game(2, seed=1)
    game.dice = (3, 4, 2, 2, 2, 2)
    options = joint_options(game)
    assert any(o.white is None and o.color == (0, 5, False) for o in options)
    assert not any(o.white == (0, 7, False) and o.color == (0, 5, False)
                   for o in options)
    assert any(o.white is None and o.color is None and o.penalty for o in options)
    assert any(o.white is not None and o.color is None and not o.penalty
               for o in options)
    assert game.phase == 0 and game.boards[0].rows == [[], [], [], []]


def test_simultaneous_terminal_lock():
    game = Game(2, seed=1)
    game.dice = (6,) * 6
    game.locks = {1}
    for board in game.boards:
        board.rows[0] = [2, 3, 4, 5, 6]
    lock = (0, 12, True)
    options = joint_options(game)
    both = [o for o in options if o.white == lock and o.intervening == (lock,)]
    assert len(both) == 1
    assert both[0].terminal and both[0].color is None
    assert both[0].scores == (28, 28)
    assert game.locks == {1}


def test_invalid_phase_and_finished():
    game = Game(2)
    game.step(None)
    with pytest.raises(ValueError):
        joint_options(game)
    game.phase = 0
    game.locks = {0, 1}
    with pytest.raises(ValueError):
        joint_options(game)
