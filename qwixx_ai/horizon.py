"""Isolated white-roll scoring model and active-roll forced penalty risk."""
from functools import lru_cache
from itertools import product

from .core import ORDER
from .markov_rows import WEIGHTS


@lru_cache(maxsize=32768)
def row_value(marks: int, last: int, rolls: int) -> float:
    """Optimal expected additional points with a fixed white-roll horizon.

    Normalized positions increase in marking order. A lock includes its
    bonus mark and terminates this row. Other rows and external locks are
    intentionally excluded.
    """
    if not (0 <= marks <= 10 and -1 <= last <= 9 and 0 <= rolls <= 64):
        raise ValueError("Invalid row state or horizon")
    if (marks == 0) != (last == -1) or marks > last + 1:
        raise ValueError("Inconsistent row state")
    if rolls == 0:
        return 0.0
    wait = row_value(marks, last, rolls - 1)
    gain = 0.0
    for pos in range(last + 1, 11):
        if pos == 10:
            if marks < 5:
                continue
            take = 2 * marks + 3
        else:
            take = marks + 1 + row_value(marks + 1, pos, rolls - 1)
        gain += WEIGHTS[pos] * max(0.0, take - wait)
    return wait + gain / 36


def forced_penalty_probability(board, locks) -> float:
    """Exact probability of no legal white OR colored mark on a fresh roll.

    Conditional on the supplied board and locks; assumes the player is
    active and will take any legal mark to avoid a penalty. This is a
    lower bound on strategic passing risk, not a game-end prediction.
    """
    colors = tuple(c for c in range(4) if c not in locks)
    legal = {c: {n for n in ORDER[c] if board.can(c, n, locks)}
             for c in colors}
    total = 0.0
    for a, b in product(range(1, 7), repeat=2):
        if any(a + b in legal[c] for c in colors):
            continue
        probability = 1.0
        for c in colors:
            misses = sum(a + d not in legal[c] and b + d not in legal[c]
                         for d in range(1, 7))
            probability *= misses / 6
        total += probability
    return total / 36
