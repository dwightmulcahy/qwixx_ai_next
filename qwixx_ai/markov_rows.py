"""Single-row white-dice race-to-lock model (Qwixx Strategy, 2016).

Positions are normalized to 0..10 in marking order. The endpoint is
excluded: the target is five marks, not an actual lock.
"""
from functools import lru_cache
from math import inf

WEIGHTS = (1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1)


@lru_cache(maxsize=None)
def expected_rolls(marks: int, last: int) -> float:
    """Optimal expected white-dice rolls until five marks."""
    if not 0 <= marks <= 10 or not -1 <= last <= 9:
        raise ValueError("Invalid row state")
    if (marks == 0) != (last == -1) or marks > last + 1:
        raise ValueError("Inconsistent row state")
    if marks >= 5:
        return 0.0
    if marks + 9 - last < 5:
        return inf
    successors = sorted(
        (expected_rolls(marks + 1, pos), WEIGHTS[pos])
        for pos in range(last + 1, 10)
        if marks + 1 + 9 - pos >= 5
    )
    # For an acceptance set A, T = (36 + sum(w*T_next))/sum(w).
    # Include successors in increasing value order until waiting is better.
    weight = 0
    total = 36.0
    for value, frequency in successors:
        if weight and value >= total / weight:
            break
        total += frequency * value
        weight += frequency
    return total / weight


def race_gain(marks: int, last: int, position: int) -> float:
    """Positive values indicate faster progress toward lock eligibility."""
    if not last < position <= 9:
        raise ValueError("Invalid nonterminal move")
    before = expected_rolls(marks, last)
    after = expected_rolls(marks + 1, position)
    if before == inf:
        return 0.0
    return before - after
