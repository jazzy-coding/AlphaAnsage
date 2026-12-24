"""Unit tests for alphaansage.game.arrays.

The main check is the round trip: converting a state to arrays and back gives
an equal state, at every step of random games. The Numba tests check that
compiled code can use the arrays, and can deal the reference engine's decks.
"""

import dataclasses
import random
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numba import njit

from alphaansage.game.actions import apply, is_terminal, legal_actions
from alphaansage.game.arrays import (
    MAX_ROUNDS,
    NONE,
    StateArrays,
    empty_arrays,
    from_game_states,
    to_game_state,
)
from alphaansage.game.cards import NUM_CARDS, mix64, shuffled_deck
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, num_rounds
from alphaansage.game.state import GameState, Phase, Trick, new_game, start_round

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))

SHAPES: dict[str, tuple[int, ...]] = {
    "deck": (NUM_CARDS,),
    "hands": (MAX_PLAYERS,),
    "played": (NUM_CARDS,),
    "leaders": (MAX_ROUNDS,),
    "bids": (MAX_PLAYERS,),
    "tricks_won": (MAX_PLAYERS,),
    "scores": (MAX_PLAYERS,),
    "round_scores": (MAX_ROUNDS, MAX_PLAYERS),
}
"""The shape of each array after the game axis; the others have one entry per game."""


def random_states(players: int, seed: int) -> list[GameState]:
    """Return every state of a random game, from new_game to the end."""
    rng = random.Random(seed)
    states = [new_game(players, seed)]
    while not is_terminal(states[-1]):
        states.append(apply(states[-1], rng.choice(legal_actions(states[-1]))))
    return states


def play_state(completed: int, in_progress: int) -> GameState:
    """Return a 3-player state from round 3, after some tricks and cards."""
    rng = random.Random(0)
    state = start_round(3, 0, 3, ((0, 0, 0),) * 2)
    while (
        state.current_trick is None
        or len(state.trick_history) < completed
        or len(state.current_trick.cards) < in_progress
    ):
        state = apply(state, rng.choice(legal_actions(state)))
    return state


# --------------------------------------------------------------- round trips
@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_every_state_of_a_game_round_trips(players: int) -> None:
    states = random_states(players, seed=1)
    arrays = from_game_states(states)
    for game, state in enumerate(states):
        assert to_game_state(arrays, game) == state


@settings(deadline=None, max_examples=50)
@given(st.integers(MIN_PLAYERS, MAX_PLAYERS), st.integers(-(2**63), 2**63 - 1), st.data())
def test_any_round_start_round_trips(players: int, seed: int, data: st.DataObject) -> None:
    round_number = data.draw(st.integers(1, num_rounds(players)))
    points = st.integers(-20, 22).map(lambda tens: 10 * tens)
    row = st.tuples(*[points] * players)
    history = data.draw(st.lists(row, min_size=round_number - 1, max_size=round_number - 1))
    state = start_round(players, seed, round_number, history)
    assert to_game_state(from_game_states([state]), 0) == state


def test_random_games_reach_every_phase() -> None:
    # Otherwise the round trips above would not cover all of them.
    phases = {state.phase for n in PLAYER_COUNTS for state in random_states(n, seed=1)}
    assert phases == set(Phase)


def test_round_trip_gives_plain_python_values() -> None:
    state = to_game_state(from_game_states([play_state(1, 1)]), 0)
    assert state.current_trick is not None
    values = [
        state.seed,
        state.num_players,
        state.round_number,
        state.to_act,
        state.turned_up,
        state.current_trick.leader,
        *state.current_trick.cards,
        *state.hands[0],
        *state.undealt,
        *state.bids,
        *state.tricks_won,
        *state.scores,
        *state.round_scores[0],
    ]
    assert {type(value) for value in values} == {int}


def test_games_with_different_player_counts_share_a_batch() -> None:
    states = [random_states(n, seed=2)[50 * n] for n in PLAYER_COUNTS]
    arrays = from_game_states(states)
    assert [to_game_state(arrays, game) for game in range(len(states))] == states


def test_a_deal_that_is_not_the_seeds_round_trips() -> None:
    # As in a deal sampled by a search, or a state built by hand.
    state = dataclasses.replace(play_state(1, 1), seed=12345)
    assert to_game_state(from_game_states([state]), 0) == state


# --------------------------------------------------------------- layout
@pytest.mark.parametrize("num_games", [0, 1, 5])
def test_empty_arrays_have_the_documented_shapes(num_games: int) -> None:
    for name, array in empty_arrays(num_games)._asdict().items():
        assert array.shape == (num_games, *SHAPES.get(name, ())), name


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_deck_of_a_new_round_is_the_shuffled_deck(players: int) -> None:
    for r in range(1, num_rounds(players) + 1):
        arrays = from_game_states([start_round(players, 9, r, ((0,) * players,) * (r - 1))])
        assert arrays.deck[0].tolist() == shuffled_deck(mix64(mix64(9) + r))


def test_layout_of_a_state_in_play() -> None:
    state = play_state(completed=1, in_progress=2)
    arrays = from_game_states([state])
    assert state.current_trick is not None
    first, current = state.trick_history[0], state.current_trick
    assert arrays.num_played[0] == 5
    assert arrays.played[0].tolist() == [*first.cards, *current.cards] + [NONE] * 55
    assert arrays.leaders[0].tolist() == [first.leader, current.leader] + [NONE] * 18
    assert arrays.phase[0] == Phase.PLAY.value
    assert arrays.to_act[0] == state.to_act
    for seat in range(3):
        held = {c for c in range(NUM_CARDS) if int(arrays.hands[0, seat]) >> c & 1}
        assert held == set(state.hands[seat])
    assert arrays.hands[0, 3:].tolist() == [0, 0, 0]
    assert arrays.bids[0].tolist() == [*state.bids, NONE, NONE, NONE]
    assert arrays.tricks_won[0].tolist() == [*state.tricks_won, 0, 0, 0]


# --------------------------------------------------------------- rejected states
def rejected(state: GameState, message: str, **changes: Any) -> None:
    """Check that a state is accepted, but not once the changes are applied."""
    from_game_states([state])
    with pytest.raises(ValueError, match=message):
        from_game_states([dataclasses.replace(state, **changes)])


def test_invalid_state_is_rejected() -> None:
    rejected(new_game(3, 0), "deals round", dealer=2)


@pytest.mark.parametrize("seed", [2**63, -(2**63) - 1])
def test_seed_outside_64_signed_bits_is_rejected(seed: int) -> None:
    rejected(new_game(3, 0), "64 signed bits", seed=seed)


def test_missing_turned_up_card_is_rejected() -> None:
    state = play_state(0, 0)
    assert state.turned_up is not None
    rejected(
        state,
        "turned up in every round",
        turned_up=None,
        trump=None,
        undealt=(state.turned_up, *state.undealt),
    )


def test_completed_trick_of_the_wrong_length_is_rejected() -> None:
    state = play_state(1, 0)
    trick = state.trick_history[0]
    rejected(
        state,
        "completed trick",
        trick_history=(Trick(trick.leader, trick.cards[:2]),),
        undealt=(*state.undealt, trick.cards[2]),
    )


def test_full_trick_in_progress_is_rejected() -> None:
    state = play_state(1, 0)
    rejected(
        state,
        "in progress",
        trick_history=(),
        tricks_won=(0, 0, 0),
        current_trick=state.trick_history[0],
    )


def test_seat_without_a_full_deal_is_rejected() -> None:
    state = play_state(0, 0)
    first, second, third = state.hands
    rejected(state, "dealt 3 cards", hands=(first[1:], (*second, first[0]), third))


# --------------------------------------------------------------- compiled code
def test_compiled_code_can_read_and_change_the_arrays() -> None:
    def take_lowest_card(arrays: StateArrays, game: int) -> int:
        """Remove the lowest card from the hand of the seat to act, and return its bit."""
        seat = arrays.to_act[game]
        hand = arrays.hands[game, seat]
        lowest = hand & -hand
        arrays.hands[game, seat] = hand ^ lowest
        return int(lowest)

    states = [play_state(0, 0), play_state(1, 1)]
    arrays = from_game_states(states)
    compiled = njit()(take_lowest_card)
    for game, state in enumerate(states):
        assert state.to_act is not None
        hand = state.hands[state.to_act]
        assert compiled(arrays, game) == 1 << min(hand)
        after = set(to_game_state(arrays, game).hands[state.to_act])
        assert after == set(hand) - {min(hand)}


def test_compiled_shuffle_gives_the_reference_decks() -> None:
    def mix(value: Any) -> Any:
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return value ^ (value >> np.uint64(31))

    compiled_mix = njit()(mix)

    def shuffle(seed: int, round_number: int) -> Any:
        key = compiled_mix(compiled_mix(np.uint64(seed)) + np.uint64(round_number))
        deck = np.arange(NUM_CARDS).astype(np.int8)
        for i in range(NUM_CARDS - 1, 0, -1):
            key += np.uint64(0x9E3779B97F4A7C15)
            j = np.int64(compiled_mix(key) % np.uint64(i + 1))
            deck[i], deck[j] = deck[j], deck[i]
        return deck

    compiled = njit()(shuffle)
    for seed in (0, 1, -1, 2**63 - 1, -(2**63)):
        for r in (1, 2, 20):
            expected = shuffled_deck(mix64(mix64(seed) + r))
            assert compiled(seed, r).tolist() == expected
