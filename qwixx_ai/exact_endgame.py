"""Conservative exact terminal evaluation without sampling future dice."""


def guaranteed_win(game, action):
    """True only if every legal continuation of this roll ends in a sole win.

    Opponent choices are adversarial; later focal choices are also enumerated
    conservatively. Never inspect future random rolls.
    """
    focal = game.actor
    turn = game.turn

    def visit(state):
        if state.done:
            scores = state.scores()
            return all(scores[focal] > score for i, score in enumerate(scores)
                       if i != focal)
        if state.turn != turn:
            return False
        for move in [None, *state.legal()]:
            child = state.clone()
            child.step(move)
            if not visit(child):
                return False
        return True

    child = game.clone()
    child.step(action)
    return visit(child)


def winning_actions(game):
    """Return guaranteed winning actions, including pass if applicable."""
    if game.done:
        return []
    # Without an existing lock, a lockable white endpoint or a fourth
    # penalty, terminal outcomes are uncommon; leave optimization to callers.
    return [action for action in [None, *game.legal()]
            if guaranteed_win(game, action)]
