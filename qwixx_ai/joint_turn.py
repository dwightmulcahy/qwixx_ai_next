"""Public-roll joint decisions, conditional on intervening white choices."""
from dataclasses import dataclass

from .core import Game

Action = tuple[int, int, bool] | None


@dataclass(frozen=True)
class TurnOption:
    white: Action
    intervening: tuple[Action, ...]
    color: Action
    scores: tuple[int, ...]
    terminal: bool
    penalty: bool


def joint_options(game: Game) -> list[TurnOption]:
    """Enumerate legal active-turn paths, not a probability distribution.

    Opponent white choices are explicit contingencies, not choices controlled
    by the focal player. A caller must aggregate them by an opponent model
    before ranking white actions. No future dice are used in evaluation.
    """
    if game.done or game.phase != 0:
        raise ValueError("Expected a live active white decision")
    focal = game.active
    penalties = game.boards[focal].penalties
    result: list[TurnOption] = []

    def record(state: Game, white: Action, intervening: tuple[Action, ...],
               color: Action) -> None:
        result.append(TurnOption(
            white, intervening, color, tuple(state.scores()), state.done,
            state.boards[focal].penalties > penalties,
        ))

    def visit(state: Game, white: Action,
              intervening: tuple[Action, ...]) -> None:
        if state.done:
            record(state, white, intervening, None)
            return
        for action in [None, *state.legal()]:
            child = state.clone()
            child.step(action)
            if state.phase == state.n:
                record(child, white, intervening, action)
            else:
                visit(child, white, (*intervening, action))

    for white in [None, *game.legal()]:
        child = game.clone()
        child.step(white)
        visit(child, white, ())
    return result
