"""Module for playing whole games of random legal actions, for tests and benchmarks.

random_playout plays a game from new_game to the end, choosing every action
uniformly at random from legal_actions. It is the simplest possible agent: a
baseline to benchmark the engine with, and a quick way for tests to reach
states from every part of a game.

Everything is decided by one seed: the game seed passed to new_game, which
fixes every deal, and the seed of the random.Random that chooses the
actions. The same seed and player count always give the same game, and the
global random state is never used or changed.
"""

import random
from dataclasses import dataclass

from alphaansage.game.actions import Action, apply, is_terminal, legal_actions
from alphaansage.game.state import GameState, new_game


@dataclass(frozen=True)
class Playout:
    """The result of a random playout.

    Attributes:
        final_state: The finished game, in the FINISHED phase.
        actions: Every action taken, in order, from new_game to final_state,
            or None if the playout was asked not to record them. Applying
            them one by one to new_game(num_players, seed) gives final_state.
    """

    final_state: GameState
    actions: tuple[Action, ...] | None


def random_playout(num_players: int, seed: int, *, record_actions: bool = False) -> Playout:
    """Play a whole game, taking a uniformly random legal action at every step.

    The game starts from new_game(num_players, seed). Until it is terminal,
    one action is chosen with rng.choice(legal_actions(state)) and applied,
    where rng is random.Random(seed), created once for the whole game. Every
    entry of legal_actions is equally likely, so a hand holding two Wizards
    is twice as likely to play a Wizard as a hand holding one.

    The same num_players and seed always give an equal Playout, and
    record_actions changes only whether actions is recorded, never the game
    that is played.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        seed: The seed for both the deals and the action choices. Any int is
            allowed.
        record_actions: Whether to record the actions taken. Leave it False
            for benchmarks, to skip the cost of keeping them.

    Returns:
        The finished game, with the actions taken if record_actions is True,
        and None for them otherwise.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS.
    """
    rng = random.Random(seed)
    state = new_game(num_players, seed)
    actions: list[Action] | None = [] if record_actions else None

    while not is_terminal(state):
        action = rng.choice(legal_actions(state))
        if actions is not None:
            actions.append(action)
        state = apply(state, action)

    return Playout(final_state=state, actions=None if actions is None else tuple(actions))
