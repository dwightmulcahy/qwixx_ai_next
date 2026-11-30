"""Public-state opponent features; bounds are not expected scores."""
from dataclasses import dataclass

from .core import ORDER


@dataclass(frozen=True)
class RowFeatures:
    marks: int
    remaining: int
    lockable: bool
    can_ever_lock: bool
    maximum_gain: int


def row_features(board, color, locks):
    row = board.rows[color]
    order = ORDER[color]
    count = len(row)
    if color in locks:
        return RowFeatures(count, 0, False, False, 0)
    last = order.index(row[-1]) if row else -1
    ordinary = max(0, 9 - last)
    possible = count + ordinary >= 5
    remaining = ordinary + int(possible)
    maximum = count + remaining + int(possible)
    gain = maximum * (maximum + 1) // 2 - count * (count + 1) // 2
    return RowFeatures(count, remaining, count >= 5, possible, gain)


def opponent_features(game):
    """Return per-seat public row features, excluding the current actor."""
    return {
        seat: tuple(row_features(board, color, game.locks)
                    for color in range(4))
        for seat, board in enumerate(game.boards) if seat != game.actor
    }


def denial_bounds(game, color):
    """Upper bounds on future points denied by closing a color.

    During white resolution, later seats may still lock the same row.
    Subtract their available simultaneous lock gain from the bound.
    """
    bounds = {}
    for seat, rows in opponent_features(game).items():
        gain = rows[color].maximum_gain
        board = game.boards[seat]
        offset = (seat - game.active) % game.n
        if (game.phase < game.n and offset > game.phase
                and sum(game.dice[:2]) == ORDER[color][-1]
                and board.can_lock(color, ORDER[color][-1],
                                   game.locks - game.white_locks)):
            count = len(board.rows[color])
            gain = max(0, gain - (2 * count + 3))
        bounds[seat] = gain
    return bounds
