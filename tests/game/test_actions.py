"""Unit tests for alphaansage.game.actions.

Card actions take IDs 0-59 (the card ID itself), bids 0-20 take 60-80 and the
four trump choices take 81-84.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage.game.actions import (
    BID_OFFSET,
    CARD_OFFSET,
    MAX_BID,
    NUM_ACTIONS,
    NUM_BIDS,
    NUM_TRUMP_CHOICES,
    TRUMP_OFFSET,
    Action,
    ChooseTrump,
    PlaceBid,
    PlayCard,
    decode_action,
    encode_action,
)
from alphaansage.game.cards import DECK, NUM_CARDS, Suit, parse_card
from alphaansage.game.rounds import MIN_PLAYERS, num_rounds

ALL_ACTIONS: list[Action] = [
    *(PlayCard(card) for card in DECK),
    *(PlaceBid(tricks) for tricks in range(MAX_BID + 1)),
    *(ChooseTrump(suit) for suit in Suit),
]

action_ids = st.integers(0, NUM_ACTIONS - 1)


# --------------------------------------------------------------- layout
def test_layout_constants() -> None:
    assert CARD_OFFSET == 0
    assert BID_OFFSET == 60
    assert TRUMP_OFFSET == 81
    assert NUM_ACTIONS == 85
    assert MAX_BID == 20
    assert NUM_BIDS == 21
    assert NUM_TRUMP_CHOICES == 4


def test_max_bid_is_the_largest_hand() -> None:
    assert num_rounds(MIN_PLAYERS) == MAX_BID


def test_segments_are_contiguous_and_fill_the_space() -> None:
    assert CARD_OFFSET + NUM_CARDS == BID_OFFSET
    assert BID_OFFSET + NUM_BIDS == TRUMP_OFFSET
    assert TRUMP_OFFSET + NUM_TRUMP_CHOICES == NUM_ACTIONS


def test_every_action_is_listed_once() -> None:
    assert len(ALL_ACTIONS) == NUM_ACTIONS
    assert len(set(ALL_ACTIONS)) == NUM_ACTIONS


# --------------------------------------------------------------- encoding
@pytest.mark.parametrize(
    ("action", "expected"),
    [
        pytest.param(PlayCard(0), 0, id="first-card"),
        pytest.param(PlayCard(parse_card("R7")), parse_card("R7"), id="red-seven"),
        pytest.param(PlayCard(parse_card("W4")), 59, id="last-card"),
        pytest.param(PlaceBid(0), 60, id="bid-zero"),
        pytest.param(PlaceBid(5), 65, id="bid-five"),
        pytest.param(PlaceBid(20), 80, id="bid-max"),
        pytest.param(ChooseTrump(Suit.RED), 81, id="trump-red"),
        pytest.param(ChooseTrump(Suit.BLUE), 82, id="trump-blue"),
        pytest.param(ChooseTrump(Suit.GREEN), 83, id="trump-green"),
        pytest.param(ChooseTrump(Suit.YELLOW), 84, id="trump-yellow"),
    ],
)
def test_encode_known_actions(action: Action, expected: int) -> None:
    assert encode_action(action) == expected


@pytest.mark.parametrize("card", DECK)
def test_card_action_id_is_the_card_id(card: int) -> None:
    assert encode_action(PlayCard(card)) == card


def test_encoded_ids_are_distinct_and_cover_the_space() -> None:
    ids = [encode_action(action) for action in ALL_ACTIONS]
    assert sorted(ids) == list(range(NUM_ACTIONS))


def test_each_kind_stays_in_its_segment() -> None:
    for action in ALL_ACTIONS:
        action_id = encode_action(action)
        match action:
            case PlayCard():
                assert CARD_OFFSET <= action_id < BID_OFFSET
            case PlaceBid():
                assert BID_OFFSET <= action_id < TRUMP_OFFSET
            case ChooseTrump():
                assert TRUMP_OFFSET <= action_id < NUM_ACTIONS


# --------------------------------------------------------------- round trips
@pytest.mark.parametrize("action", ALL_ACTIONS, ids=str)
def test_every_action_round_trips(action: Action) -> None:
    assert decode_action(encode_action(action)) == action


@given(action_ids)
def test_every_id_round_trips(action_id: int) -> None:
    assert encode_action(decode_action(action_id)) == action_id


@pytest.mark.parametrize(
    ("action_id", "expected"),
    [
        pytest.param(0, PlayCard(0), id="first-card"),
        pytest.param(59, PlayCard(59), id="last-card"),
        pytest.param(60, PlaceBid(0), id="bid-zero"),
        pytest.param(80, PlaceBid(20), id="bid-max"),
        pytest.param(81, ChooseTrump(Suit.RED), id="trump-red"),
        pytest.param(84, ChooseTrump(Suit.YELLOW), id="trump-yellow"),
    ],
)
def test_decode_segment_boundaries(action_id: int, expected: Action) -> None:
    assert decode_action(action_id) == expected


# --------------------------------------------------------------- bad input
@pytest.mark.parametrize("action_id", [-1, NUM_ACTIONS, NUM_ACTIONS + 10, -100])
def test_decode_out_of_range_raises(action_id: int) -> None:
    with pytest.raises(ValueError, match="action ID"):
        decode_action(action_id)


@pytest.mark.parametrize("card", [-1, NUM_CARDS, 100])
def test_encode_bad_card_raises(card: int) -> None:
    with pytest.raises(ValueError, match="card"):
        encode_action(PlayCard(card))


@pytest.mark.parametrize("tricks", [-1, MAX_BID + 1, 50])
def test_encode_bad_bid_raises(tricks: int) -> None:
    with pytest.raises(ValueError, match="bid"):
        encode_action(PlaceBid(tricks))
