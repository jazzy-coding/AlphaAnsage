"""Unit tests for alphaansage.game.rounds.

Seats are numbered 0 to num_players - 1, and "to the left" means seat + 1
(wrapping round). Rounds are numbered from 1. Seat 0 deals round 1.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage.game.cards import NUM_CARDS
from alphaansage.game.rounds import (
    MAX_PLAYERS,
    MIN_PLAYERS,
    dealer,
    first_player,
    hand_size,
    num_rounds,
)

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))
BAD_PLAYER_COUNTS = [-1, 0, 1, 2, 7, 10]

valid_players = st.integers(MIN_PLAYERS, MAX_PLAYERS)


@st.composite
def players_and_round(draw: st.DrawFn) -> tuple[int, int]:
    """Draw a valid player count and a valid round number for it."""
    players = draw(valid_players)
    round_number = draw(st.integers(1, num_rounds(players)))
    return players, round_number


# --------------------------------------------------------------- player counts
def test_player_count_limits() -> None:
    assert MIN_PLAYERS == 3
    assert MAX_PLAYERS == 6


@pytest.mark.parametrize("players", BAD_PLAYER_COUNTS)
def test_num_rounds_rejects_bad_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="player"):
        num_rounds(players)


@pytest.mark.parametrize("players", BAD_PLAYER_COUNTS)
def test_hand_size_rejects_bad_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="player"):
        hand_size(players, 1)


@pytest.mark.parametrize("players", BAD_PLAYER_COUNTS)
def test_dealer_rejects_bad_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="player"):
        dealer(players, 1)


@pytest.mark.parametrize("players", BAD_PLAYER_COUNTS)
def test_first_player_rejects_bad_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="player"):
        first_player(players, 1)


# --------------------------------------------------------------- rounds per game
@pytest.mark.parametrize(
    ("players", "rounds"),
    [(3, 20), (4, 15), (5, 12), (6, 10)],
)
def test_num_rounds(players: int, rounds: int) -> None:
    assert num_rounds(players) == rounds


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_num_rounds_is_deck_size_over_players(players: int) -> None:
    assert num_rounds(players) == NUM_CARDS // players


# --------------------------------------------------------------- hand size
@given(players_and_round())
def test_round_r_deals_r_cards(case: tuple[int, int]) -> None:
    players, round_number = case
    assert hand_size(players, round_number) == round_number


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_last_round_fits_in_the_deck(players: int) -> None:
    last = num_rounds(players)
    assert hand_size(players, last) * players <= NUM_CARDS


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_hand_size_rejects_round_zero(players: int) -> None:
    with pytest.raises(ValueError, match="round"):
        hand_size(players, 0)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_hand_size_rejects_round_past_the_last(players: int) -> None:
    with pytest.raises(ValueError, match="round"):
        hand_size(players, num_rounds(players) + 1)


# --------------------------------------------------------------- dealer rotation
@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_seat_zero_deals_first_round(players: int) -> None:
    assert dealer(players, 1) == 0


@given(players_and_round())
def test_dealer_is_a_valid_seat(case: tuple[int, int]) -> None:
    players, round_number = case
    assert 0 <= dealer(players, round_number) < players


@given(players_and_round())
def test_dealer_moves_one_seat_left_each_round(case: tuple[int, int]) -> None:
    players, round_number = case
    if round_number == num_rounds(players):
        return
    assert dealer(players, round_number + 1) == (dealer(players, round_number) + 1) % players


def test_dealer_wraps_round_the_table() -> None:
    assert [dealer(4, r) for r in range(1, 10)] == [0, 1, 2, 3, 0, 1, 2, 3, 0]


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_every_seat_deals_equally_often(players: int) -> None:
    counts = [0] * players
    for r in range(1, num_rounds(players) + 1):
        counts[dealer(players, r)] += 1
    assert max(counts) - min(counts) <= 1


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_dealer_rejects_bad_round(players: int) -> None:
    for round_number in (0, num_rounds(players) + 1):
        with pytest.raises(ValueError, match="round"):
            dealer(players, round_number)


# --------------------------------------------------------------- first to bid and lead
@given(players_and_round())
def test_first_player_sits_left_of_dealer(case: tuple[int, int]) -> None:
    players, round_number = case
    assert first_player(players, round_number) == (dealer(players, round_number) + 1) % players


@given(players_and_round())
def test_first_player_is_never_the_dealer(case: tuple[int, int]) -> None:
    players, round_number = case
    assert first_player(players, round_number) != dealer(players, round_number)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_seat_one_goes_first_in_round_one(players: int) -> None:
    assert first_player(players, 1) == 1


def test_first_player_wraps_to_seat_zero() -> None:
    assert first_player(3, 3) == 0


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_first_player_rejects_bad_round(players: int) -> None:
    for round_number in (0, num_rounds(players) + 1):
        with pytest.raises(ValueError, match="round"):
            first_player(players, round_number)
