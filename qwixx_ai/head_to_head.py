"""Seat-balanced head-to-head evaluation of deterministic policies."""
import math
from statistics import mean

from .core import Game


def paired_head_to_head(candidate, incumbent, *, rounds=5000, seed,
                        confidence=0.95):
    """Evaluate both seat assignments for each independent dice seed.

    Use a conservative Hoeffding interval on independent seed-block
    win shares in [0, 1], rather than treating paired games as independent.
    Caller must reserve evaluation seeds independently of tuning.
    """
    if rounds < 2 or not 0 < confidence < 1:
        raise ValueError("Invalid rounds or confidence")
    blocks, margins = [], []
    seats = [[], []]
    for offset in range(rounds):
        for seat in range(2):
            game = Game(n=2, seed=seed + offset)
            agents = [incumbent, incumbent]
            agents[seat] = candidate
            while not game.done:
                game.step(agents[game.actor](game))
            scores = game.scores()
            margin = scores[seat] - scores[1 - seat]
            share = 1.0 if margin > 0 else 0.5 if margin == 0 else 0.0
            seats[seat].append(share)
            margins.append(margin)
        blocks.append((seats[0][-1] + seats[1][-1]) / 2)
    share = mean(blocks)
    radius = math.sqrt(math.log(2 / (1 - confidence)) / (2 * rounds))
    lower = max(0.0, share - radius)
    return {
        "rounds": rounds, "games": 2 * rounds, "seed": seed,
        "confidence": confidence, "win_share": share,
        "ci_low": lower, "ci_high": min(1.0, share + radius),
        "by_seat": [mean(values) for values in seats],
        "mean_score_margin": mean(margins),
        "strength_gate": share >= 0.55 and lower > 0.5,
    }
