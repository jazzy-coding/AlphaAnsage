"""Unit tests for alphaansage.game.bidding.

Legal bids in round r are 0 to r inclusive. Each seat bids once, starting left
of the dealer, so the dealer bids last. There is no limit on the sum of the
bids.
"""

from itertools import pairwise

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage.game.bidding import (
    bidding_order,
    is_legal_bid,
    legal_bids,
    next_bidder,
)
from alphaansage.game.rounds import (
    MAX_PLAYERS,
    MIN_PLAYERS,
    dealer,
    first_player,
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


@st.composite
def round_and_bids(draw: st.DrawFn) -> tuple[int, int, list[int]]:
    """Draw a player count, a round, and a legal set of bids made so far."""
    players, round_number = draw(players_and_round())
    count = draw(st.integers(0, players))
    bids = draw(st.lists(st.integers(0, round_number), min_size=count, max_size=count))
    return players, round_number, bids


# --------------------------------------------------------------- legal bids
@given(players_and_round())
def test_legal_bids_are_zero_to_r(case: tuple[int, int]) -> None:
    players, round_number = case
    assert legal_bids(players, round_number) == tuple(range(round_number + 1))


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_round_one_bids_are_zero_or_one(players: int) -> None:
    assert legal_bids(players, 1) == (0, 1)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_final_round_allows_bidding_every_trick(players: int) -> None:
    last = num_rounds(players)
    assert legal_bids(players, last)[-1] == last


@given(players_and_round(), st.integers(-5, 30))
def test_is_legal_bid_matches_legal_bids(case: tuple[int, int], bid: int) -> None:
    players, round_number = case
    assert is_legal_bid(players, round_number, bid) == (bid in legal_bids(players, round_number))


@given(players_and_round())
def test_zero_is_always_legal(case: tuple[int, int]) -> None:
    players, round_number = case
    assert is_legal_bid(players, round_number, 0)


@given(players_and_round())
def test_bidding_more_than_the_hand_is_illegal(case: tuple[int, int]) -> None:
    players, round_number = case
    assert is_legal_bid(players, round_number, round_number)
    assert not is_legal_bid(players, round_number, round_number + 1)


@given(players_and_round())
def test_negative_bid_is_illegal(case: tuple[int, int]) -> None:
    players, round_number = case
    assert not is_legal_bid(players, round_number, -1)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_round_one_legality(players: int) -> None:
    assert is_legal_bid(players, 1, 0)
    assert is_legal_bid(players, 1, 1)
    assert not is_legal_bid(players, 1, 2)
    assert not is_legal_bid(players, 1, -1)


# --------------------------------------------------------------- bidding order
@given(players_and_round())
def test_every_seat_bids_exactly_once(case: tuple[int, int]) -> None:
    players, round_number = case
    order = bidding_order(players, round_number)
    assert len(order) == players
    assert sorted(order) == list(range(players))


@given(players_and_round())
def test_first_bidder_sits_left_of_dealer(case: tuple[int, int]) -> None:
    players, round_number = case
    order = bidding_order(players, round_number)
    assert order[0] == first_player(players, round_number)
    assert order[0] == (dealer(players, round_number) + 1) % players


@given(players_and_round())
def test_dealer_bids_last(case: tuple[int, int]) -> None:
    players, round_number = case
    assert bidding_order(players, round_number)[-1] == dealer(players, round_number)


@given(players_and_round())
def test_bidding_goes_round_to_the_left(case: tuple[int, int]) -> None:
    players, round_number = case
    order = bidding_order(players, round_number)
    for before, after in pairwise(order):
        assert after == (before + 1) % players


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_round_one_order(players: int) -> None:
    # Seat 0 deals round 1, so seat 1 bids first and seat 0 bids last.
    assert bidding_order(players, 1) == (*range(1, players), 0)


def test_bidding_order_wraps_round_the_table() -> None:
    # 4 players, round 3: seat 2 deals, so seat 3 bids first.
    assert bidding_order(4, 3) == (3, 0, 1, 2)


def test_bidding_order_starting_at_seat_zero() -> None:
    # 3 players, round 3: seat 2 deals, so seat 0 bids first.
    assert bidding_order(3, 3) == (0, 1, 2)


# --------------------------------------------------------------- next bidder
@given(players_and_round())
def test_first_bidder_is_next_when_no_one_has_bid(case: tuple[int, int]) -> None:
    players, round_number = case
    assert next_bidder(players, round_number, []) == first_player(players, round_number)


@given(round_and_bids())
def test_next_bidder_follows_bidding_order(case: tuple[int, int, list[int]]) -> None:
    players, round_number, bids = case
    expected = None if len(bids) == players else bidding_order(players, round_number)[len(bids)]
    assert next_bidder(players, round_number, bids) == expected


@given(players_and_round())
def test_dealer_is_next_when_everyone_else_has_bid(case: tuple[int, int]) -> None:
    players, round_number = case
    bids = [0] * (players - 1)
    assert next_bidder(players, round_number, bids) == dealer(players, round_number)


@given(players_and_round())
def test_no_one_is_next_once_everyone_has_bid(case: tuple[int, int]) -> None:
    players, round_number = case
    assert next_bidder(players, round_number, [0] * players) is None


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_round_one_bidding_sequence(players: int) -> None:
    bids: list[int] = []
    seats = []
    while (seat := next_bidder(players, 1, bids)) is not None:
        seats.append(seat)
        bids.append(1)
    assert seats == [*range(1, players), 0]


@given(round_and_bids())
def test_next_bidder_does_not_change_the_bids(case: tuple[int, int, list[int]]) -> None:
    players, round_number, bids = case
    before = list(bids)
    next_bidder(players, round_number, bids)
    assert bids == before


def test_next_bidder_accepts_a_tuple() -> None:
    assert next_bidder(4, 3, (1, 2)) == next_bidder(4, 3, [1, 2])


@given(players_and_round())
def test_no_more_bids_than_players(case: tuple[int, int]) -> None:
    players, round_number = case
    with pytest.raises(ValueError, match="bid"):
        next_bidder(players, round_number, [0] * (players + 1))


@given(players_and_round(), st.data())
def test_illegal_bid_so_far_raises(case: tuple[int, int], data: st.DataObject) -> None:
    players, round_number = case
    bad = data.draw(st.sampled_from([-1, round_number + 1]))
    position = data.draw(st.integers(0, players - 1))
    bids = [0] * players
    bids[position] = bad
    with pytest.raises(ValueError, match="bid"):
        next_bidder(players, round_number, bids[: position + 1])


# --------------------------------------------------------------- no limit on the sum
@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_dealer_may_make_bids_add_up_to_the_tricks(players: int) -> None:
    # Round 1: everyone but the dealer bids 0, so a dealer bid of 1 makes the
    # total equal the number of tricks. The house rule would forbid this.
    bids = [0] * (players - 1)
    assert is_legal_bid(players, 1, 1)
    assert next_bidder(players, 1, [*bids, 1]) is None


@given(players_and_round())
def test_all_zero_bids_are_allowed(case: tuple[int, int]) -> None:
    players, round_number = case
    assert next_bidder(players, round_number, [0] * players) is None


@given(players_and_round())
def test_everyone_may_bid_every_trick(case: tuple[int, int]) -> None:
    players, round_number = case
    assert next_bidder(players, round_number, [round_number] * players) is None


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("players", BAD_PLAYER_COUNTS)
def test_rejects_bad_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="player"):
        legal_bids(players, 1)
    with pytest.raises(ValueError, match="player"):
        is_legal_bid(players, 1, 0)
    with pytest.raises(ValueError, match="player"):
        bidding_order(players, 1)
    with pytest.raises(ValueError, match="player"):
        next_bidder(players, 1, [])


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_rejects_bad_round(players: int) -> None:
    for round_number in (0, num_rounds(players) + 1):
        with pytest.raises(ValueError, match="round"):
            legal_bids(players, round_number)
        with pytest.raises(ValueError, match="round"):
            is_legal_bid(players, round_number, 0)
        with pytest.raises(ValueError, match="round"):
            bidding_order(players, round_number)
        with pytest.raises(ValueError, match="round"):
            next_bidder(players, round_number, [])
