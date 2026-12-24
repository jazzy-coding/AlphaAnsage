"""Differential tests: the fast engine against the reference engine, over whole games.

Hypothesis picks the game seeds and every action choice. Each game is then
played in both engines at once, from the deal of round 1 to the end, and they
must agree after every action on:

- the legal actions, and that an illegal one is rejected without a change;
- the whole state, which includes the scores and every round's points;
- the arrays themselves, so that nothing stale is left in unused entries.

The reference engine is the oracle here. It is checked in turn by the property
tests and by the golden rounds, which also run through the fast engine.
"""

import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from alphaansage.game.actions import (
    NUM_ACTIONS,
    apply,
    decode_action,
    encode_action,
    is_terminal,
    legal_actions,
    returns,
)
from alphaansage.game.arrays import StateArrays, from_game_states, to_game_state
from alphaansage.game.fast import legal_mask, new_games, step
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS
from alphaansage.game.state import GameState, new_game

# Without the JIT, NumPy warns when the shuffle's 64-bit arithmetic wraps, as it should.
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered in scalar:RuntimeWarning")

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))

# As in the property tests, each example is a whole game, or several.
whole_game = settings(deadline=None, max_examples=50)
whole_batch = settings(deadline=None, max_examples=20)

game_seeds = st.integers(-(2**63), 2**63 - 1)
choice_seeds = st.integers(0, 2**32 - 1)
"""Seeds the random.Random that picks the actions; see test_properties for why."""


def assert_same(arrays: StateArrays, game: int, state: GameState) -> None:
    """Assert that a game of the batch equals a reference state, in both forms."""
    assert to_game_state(arrays, game) == state

    # A GameState does not say where in the hand a played card was dealt, so
    # the deck can only be compared until the first card is played.
    skipped = {"deck"} if arrays.num_played[game] > 0 else set()
    for name, expected in from_game_states([state])._asdict().items():
        if name not in skipped:
            assert np.array_equal(getattr(arrays, name)[game], expected[0]), name


def assert_same_legal_actions(arrays: StateArrays, game: int, state: GameState) -> list[int]:
    """Assert that both engines allow the same actions, and return their IDs."""
    mask = np.ones(NUM_ACTIONS, np.bool_)  # Stale entries must be cleared.
    legal_mask(arrays, game, mask)
    legal = [encode_action(action) for action in legal_actions(state)]
    assert np.flatnonzero(mask).tolist() == legal
    return legal


def step_both(
    arrays: StateArrays, game: int, state: GameState, chooser: random.Random
) -> GameState:
    """Take one random legal action in both engines, comparing them before and after.

    An illegal action is tried first, which must leave the game as it was.

    Returns:
        The reference engine's new state.
    """
    legal = assert_same_legal_actions(arrays, game, state)
    illegal = chooser.choice([i for i in range(NUM_ACTIONS) if i not in legal])
    with pytest.raises(ValueError, match="not legal"):
        apply(state, decode_action(illegal))
    with pytest.raises(ValueError, match="not legal"):
        step(arrays, game, illegal)

    action = chooser.choice(legal)
    after = apply(state, decode_action(action))
    step(arrays, game, action)
    assert_same(arrays, game, after)
    return after


@pytest.mark.parametrize("num_players", PLAYER_COUNTS)
@whole_game
@given(seed=game_seeds, choice_seed=choice_seeds)
def test_engines_agree_at_every_step(num_players: int, seed: int, choice_seed: int) -> None:
    chooser = random.Random(choice_seed)
    state = new_game(num_players, seed)
    arrays = new_games(num_players, [seed])
    assert_same(arrays, 0, state)
    while not is_terminal(state):
        state = step_both(arrays, 0, state, chooser)

    assert assert_same_legal_actions(arrays, 0, state) == []
    assert tuple(arrays.scores[0, :num_players].tolist()) == returns(state)


@whole_batch
@given(
    games=st.lists(st.tuples(st.sampled_from(PLAYER_COUNTS), game_seeds), min_size=2, max_size=4),
    choice_seed=choice_seeds,
)
def test_engines_agree_on_interleaved_games(games: list[tuple[int, int]], choice_seed: int) -> None:
    """Play a batch of mixed player counts in random order: no game may disturb another."""
    chooser = random.Random(choice_seed)
    states = [new_game(num_players, seed) for num_players, seed in games]
    arrays = from_game_states(states)
    unfinished = list(range(len(games)))
    while unfinished:
        game = chooser.choice(unfinished)
        states[game] = step_both(arrays, game, states[game], chooser)
        if is_terminal(states[game]):
            unfinished.remove(game)

    for game, state in enumerate(states):
        assert_same(arrays, game, state)
