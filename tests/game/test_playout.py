"""Unit tests for alphaansage.game.playout.

Most tests play seeded games at every player count. The playouts are
cached, so tests that only look at a game share it; tests about determinism
or the random state call random_playout directly.
"""

import random
from functools import cache

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from alphaansage.game.actions import (
    Action,
    ChooseTrump,
    PlaceBid,
    PlayCard,
    apply,
    is_terminal,
    legal_actions,
)
from alphaansage.game.cards import is_wizard
from alphaansage.game.playout import Playout, random_playout
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, num_rounds
from alphaansage.game.state import GameState, Phase, new_game, start_round, validate_state

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))

GAMES = [
    pytest.param(players, seed, id=f"{players}-players-seed-{seed}")
    for players in PLAYER_COUNTS
    for seed in (0, 1)
]


@cache
def recorded(players: int, seed: int) -> Playout:
    """Return random_playout(players, seed) with its actions, cached across tests."""
    return random_playout(players, seed, record_actions=True)


def recorded_actions(players: int, seed: int) -> tuple[Action, ...]:
    """Return the actions of the cached recorded playout."""
    actions = recorded(players, seed).actions
    assert actions is not None
    return actions


def replay(players: int, seed: int, actions: tuple[Action, ...]) -> list[GameState]:
    """Apply actions in order from new_game, returning every state passed through."""
    states = [new_game(players, seed)]
    for action in actions:
        states.append(apply(states[-1], action))
    return states


def reference_playout(players: int, seed: int) -> tuple[GameState, tuple[Action, ...]]:
    """Play a game exactly as random_playout's docstring describes."""
    rng = random.Random(seed)
    state = new_game(players, seed)
    actions: list[Action] = []
    while not is_terminal(state):
        action = rng.choice(legal_actions(state))
        actions.append(action)
        state = apply(state, action)
    return state, tuple(actions)


def wizard_rounds(players: int, seed: int) -> int:
    """Return how many rounds of a game turn up a Wizard, so the dealer chooses trump."""
    count = 0
    for r in range(1, num_rounds(players) + 1):
        zeros = ((0,) * players,) * (r - 1)
        turned_up = start_round(players, seed, r, zeros).turned_up
        count += turned_up is not None and is_wizard(turned_up)
    return count


# ------------------------------------------------------------ the final state
@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_playout_ends_in_a_finished_game(players: int, seed: int) -> None:
    end = recorded(players, seed).final_state
    validate_state(end)
    assert is_terminal(end)
    assert end.phase == Phase.FINISHED
    assert end.round_number == num_rounds(players)
    assert len(end.round_scores) == num_rounds(players)


@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_playout_uses_the_player_count_and_seed(players: int, seed: int) -> None:
    end = recorded(players, seed).final_state
    assert end.num_players == players
    assert end.seed == seed


@given(players=st.integers(MIN_PLAYERS, MAX_PLAYERS), seed=st.integers())
@settings(max_examples=10, deadline=None)
def test_any_seed_plays_to_a_valid_finished_game(players: int, seed: int) -> None:
    end = random_playout(players, seed).final_state
    validate_state(end)
    assert is_terminal(end)


@pytest.mark.parametrize("players", [MIN_PLAYERS - 1, MAX_PLAYERS + 1, 0, -3])
def test_invalid_player_count_raises(players: int) -> None:
    with pytest.raises(ValueError, match="num_players"):
        random_playout(players, 0)


# ---------------------------------------------------------------- determinism
@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_same_seed_gives_an_identical_game(players: int, seed: int) -> None:
    first = random_playout(players, seed, record_actions=True)
    second = random_playout(players, seed, record_actions=True)
    assert first == second


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_different_seeds_give_different_games(players: int) -> None:
    assert recorded_actions(players, 0) != recorded_actions(players, 1)


@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_playout_does_not_use_the_global_random_state(players: int, seed: int) -> None:
    random.seed(1)
    first = random_playout(players, seed, record_actions=True)
    random.seed(2)
    assert random_playout(players, seed, record_actions=True) == first


@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_playout_does_not_change_the_global_random_state(players: int, seed: int) -> None:
    random.seed(3)
    before = random.getstate()
    random_playout(players, seed)
    assert random.getstate() == before


@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_playout_chooses_actions_as_documented(players: int, seed: int) -> None:
    end, actions = reference_playout(players, seed)
    assert recorded(players, seed) == Playout(final_state=end, actions=actions)


# ------------------------------------------------------------ recorded actions
@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_not_recording_actions_plays_the_same_game(players: int, seed: int) -> None:
    playout = random_playout(players, seed)
    assert playout.actions is None
    assert playout.final_state == recorded(players, seed).final_state


@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_recorded_actions_replay_to_the_final_state(players: int, seed: int) -> None:
    states = replay(players, seed, recorded_actions(players, seed))
    assert states[-1] == recorded(players, seed).final_state


@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_every_recorded_action_is_legal_when_taken(players: int, seed: int) -> None:
    actions = recorded_actions(players, seed)
    states = replay(players, seed, actions)
    for state, action in zip(states, actions, strict=False):
        assert not is_terminal(state)
        assert action in legal_actions(state)


@pytest.mark.parametrize(("players", "seed"), GAMES)
def test_recorded_actions_cover_every_decision(players: int, seed: int) -> None:
    actions = recorded_actions(players, seed)
    rounds = num_rounds(players)
    assert sum(isinstance(action, PlaceBid) for action in actions) == players * rounds
    assert sum(isinstance(action, PlayCard) for action in actions) == players * sum(
        range(1, rounds + 1)
    )
    assert sum(isinstance(action, ChooseTrump) for action in actions) == wizard_rounds(
        players, seed
    )
