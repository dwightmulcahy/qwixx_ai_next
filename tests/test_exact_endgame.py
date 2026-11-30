from qwixx_ai.core import Game
from qwixx_ai.exact_endgame import guaranteed_win, winning_actions


def test_simultaneous_lock_can_erase_lead():
    game = Game(2, seed=1)
    game.locks = {1}
    game.dice = (6,) * 6
    game.boards[0].rows[0] = [2, 3, 4, 5, 6]
    game.boards[1].rows[0] = [2, 3, 4, 5, 6, 7]
    action = (0, 12, True)
    assert not guaranteed_win(game, action)
    game.boards[0].rows[1] = [2, 3, 4, 5, 6, 7, 12]
    assert guaranteed_win(game, action)
    assert action in winning_actions(game)
    assert game.phase == 0
    assert game.locks == {1}


def test_fourth_penalty_can_win():
    game = Game(2, seed=2)
    game.phase = 2
    game.boards[0].penalties = 3
    game.boards[0].rows[0] = list(range(2, 11))
    assert guaranteed_win(game, None)
    game.step(None)
    assert winning_actions(game) == []


def test_nonterminal_is_not_guaranteed():
    game = Game(2, seed=3)
    assert not guaranteed_win(game, None)
    assert winning_actions(game) == []
