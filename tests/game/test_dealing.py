"""Unit tests for alphaansage.game.dealing.

Cards are dealt one at a time from the front of the deck, starting left of
the dealer. The next card is turned up, except in the final round, when the
whole deck has been dealt.
"""

import dataclasses
import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage.game.cards import (
    DECK,
    NUM_CARDS,
    Suit,
    is_jester,
    is_wizard,
    make_card,
    shuffled_deck,
    suit_of,
)
from alphaansage.game.dealing import Deal, deal, dealer_chooses_trump, trump_suit
from alphaansage.game.rounds import (
    MAX_PLAYERS,
    MIN_PLAYERS,
    first_player,
    num_rounds,
)

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))
BAD_PLAYER_COUNTS = [-1, 0, 1, 2, 7, 10]
WIZARDS = [c for c in DECK if is_wizard(c)]
JESTERS = [c for c in DECK if is_jester(c)]
SUITED = [c for c in DECK if not is_wizard(c) and not is_jester(c)]

valid_players = st.integers(MIN_PLAYERS, MAX_PLAYERS)
seeds = st.integers(0, 2**32 - 1)


@st.composite
def players_and_round(draw: st.DrawFn) -> tuple[int, int]:
    """Draw a valid player count and a valid round number for it."""
    players = draw(valid_players)
    round_number = draw(st.integers(1, num_rounds(players)))
    return players, round_number


@st.composite
def players_and_early_round(draw: st.DrawFn) -> tuple[int, int]:
    """Draw a valid player count and any round but the final one."""
    players = draw(valid_players)
    round_number = draw(st.integers(1, num_rounds(players) - 1))
    return players, round_number


def deck_turning_up(card: int, players: int, round_number: int) -> list[int]:
    """Return a full deck that turns up the given card in the given round."""
    deck = [c for c in DECK if c != card]
    deck.insert(players * round_number, card)
    return deck


def dealt_cards(result: Deal) -> list[int]:
    """Return every card in every hand."""
    return [card for hand in result.hands for card in hand]


# --------------------------------------------------------------- hands
@given(players_and_round(), seeds)
def test_one_hand_per_seat(case: tuple[int, int], seed: int) -> None:
    players, round_number = case
    result = deal(shuffled_deck(random.Random(seed)), players, round_number)
    assert len(result.hands) == players


@given(players_and_round(), seeds)
def test_round_r_deals_r_cards_to_each_hand(case: tuple[int, int], seed: int) -> None:
    players, round_number = case
    result = deal(shuffled_deck(random.Random(seed)), players, round_number)
    assert all(len(hand) == round_number for hand in result.hands)


@given(players_and_round(), seeds)
def test_no_card_is_dealt_twice(case: tuple[int, int], seed: int) -> None:
    players, round_number = case
    result = deal(shuffled_deck(random.Random(seed)), players, round_number)
    cards = dealt_cards(result)
    if result.turned_up is not None:
        cards.append(result.turned_up)
    assert len(cards) == len(set(cards))


@given(players_and_round(), seeds)
def test_cards_come_off_the_top_of_the_deck(case: tuple[int, int], seed: int) -> None:
    players, round_number = case
    deck = shuffled_deck(random.Random(seed))
    result = deal(deck, players, round_number)
    used = players * round_number
    assert sorted(dealt_cards(result)) == sorted(deck[:used])
    if result.turned_up is not None:
        assert result.turned_up == deck[used]


@given(players_and_round())
def test_deals_one_card_at_a_time_starting_left_of_dealer(case: tuple[int, int]) -> None:
    players, round_number = case
    deck = list(DECK)
    result = deal(deck, players, round_number)
    start = first_player(players, round_number)
    expected: list[list[int]] = [[] for _ in range(players)]
    for i in range(players * round_number):
        expected[(start + i) % players].append(deck[i])
    assert result.hands == tuple(tuple(hand) for hand in expected)


def test_deal_example() -> None:
    # 3 players, round 2: seat 1 deals, so seat 2 gets the first card.
    result = deal(list(DECK), 3, 2)
    assert result.hands == ((1, 4), (2, 5), (0, 3))
    assert result.turned_up == 6


# --------------------------------------------------------------- the deck
@given(players_and_round(), seeds)
def test_deal_does_not_change_the_deck(case: tuple[int, int], seed: int) -> None:
    players, round_number = case
    deck = shuffled_deck(random.Random(seed))
    before = list(deck)
    deal(deck, players, round_number)
    assert deck == before


@given(players_and_round(), seeds)
def test_same_seed_gives_same_deal(case: tuple[int, int], seed: int) -> None:
    players, round_number = case
    first = deal(shuffled_deck(random.Random(seed)), players, round_number)
    second = deal(shuffled_deck(random.Random(seed)), players, round_number)
    assert first == second


def test_deal_is_immutable() -> None:
    result = deal(list(DECK), 4, 3)
    assert isinstance(result.hands, tuple)
    assert all(isinstance(hand, tuple) for hand in result.hands)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.turned_up = None  # type: ignore[misc]


def test_deal_accepts_a_tuple_deck() -> None:
    assert deal(DECK, 4, 3) == deal(list(DECK), 4, 3)


@pytest.mark.parametrize(
    "deck",
    [
        [],
        list(DECK)[:-1],
        [*DECK, 0],
        [0, *DECK[1:-1], 0],
        [*DECK[:-1], NUM_CARDS],
        [*DECK[1:], -1],
    ],
    ids=["empty", "short", "long", "duplicate", "too-high-id", "negative-id"],
)
def test_deal_rejects_a_deck_that_is_not_full(deck: list[int]) -> None:
    with pytest.raises(ValueError, match="deck"):
        deal(deck, 4, 1)


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("players", BAD_PLAYER_COUNTS)
def test_deal_rejects_bad_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="player"):
        deal(list(DECK), players, 1)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_deal_rejects_bad_round(players: int) -> None:
    for round_number in (0, num_rounds(players) + 1):
        with pytest.raises(ValueError, match="round"):
            deal(list(DECK), players, round_number)


# --------------------------------------------------------------- the turned-up card
@given(players_and_early_round(), seeds)
def test_a_card_is_turned_up_before_the_final_round(case: tuple[int, int], seed: int) -> None:
    players, round_number = case
    result = deal(shuffled_deck(random.Random(seed)), players, round_number)
    assert result.turned_up is not None


@pytest.mark.parametrize("players", PLAYER_COUNTS)
@pytest.mark.parametrize("suit", list(Suit))
def test_turned_up_suited_card_is_trump(players: int, suit: Suit) -> None:
    card = make_card(suit, 7)
    result = deal(deck_turning_up(card, players, 1), players, 1)
    assert result.turned_up == card
    assert not dealer_chooses_trump(result.turned_up)
    assert trump_suit(result.turned_up) == suit


@pytest.mark.parametrize("players", PLAYER_COUNTS)
@pytest.mark.parametrize("jester", JESTERS)
def test_turned_up_jester_means_no_trump(players: int, jester: int) -> None:
    result = deal(deck_turning_up(jester, players, 1), players, 1)
    assert result.turned_up == jester
    assert not dealer_chooses_trump(result.turned_up)
    assert trump_suit(result.turned_up) is None


@pytest.mark.parametrize("players", PLAYER_COUNTS)
@pytest.mark.parametrize("wizard", WIZARDS)
def test_turned_up_wizard_lets_the_dealer_choose(players: int, wizard: int) -> None:
    result = deal(deck_turning_up(wizard, players, 1), players, 1)
    assert result.turned_up == wizard
    assert dealer_chooses_trump(result.turned_up)
    for suit in Suit:
        assert trump_suit(result.turned_up, chosen=suit) == suit


# --------------------------------------------------------------- the final round
@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_final_round_deals_the_whole_deck(players: int) -> None:
    deck = shuffled_deck(random.Random(players))
    result = deal(deck, players, num_rounds(players))
    assert sorted(dealt_cards(result)) == list(DECK)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_final_round_has_no_turned_up_card_and_no_trump(players: int) -> None:
    deck = shuffled_deck(random.Random(players))
    result = deal(deck, players, num_rounds(players))
    assert result.turned_up is None
    assert not dealer_chooses_trump(result.turned_up)
    assert trump_suit(result.turned_up) is None


# --------------------------------------------------------------- trump rules
@pytest.mark.parametrize("card", list(DECK))
def test_dealer_chooses_trump_only_for_a_wizard(card: int) -> None:
    assert dealer_chooses_trump(card) == is_wizard(card)


def test_dealer_does_not_choose_when_nothing_is_turned_up() -> None:
    assert dealer_chooses_trump(None) is False


@pytest.mark.parametrize("card", SUITED)
def test_every_suited_card_makes_its_suit_trump(card: int) -> None:
    trump = trump_suit(card)
    assert trump is not None
    assert trump == suit_of(card)


@pytest.mark.parametrize("wizard", WIZARDS)
def test_wizard_without_a_chosen_suit_raises(wizard: int) -> None:
    with pytest.raises(ValueError, match="Wizard"):
        trump_suit(wizard)


@pytest.mark.parametrize("card", [SUITED[0], JESTERS[0], None])
def test_choosing_a_suit_without_a_wizard_raises(card: int | None) -> None:
    with pytest.raises(ValueError, match="Wizard"):
        trump_suit(card, chosen=Suit.RED)


@pytest.mark.parametrize("card", [-1, NUM_CARDS, 1000])
def test_out_of_range_turned_up_card_raises(card: int) -> None:
    with pytest.raises(ValueError, match="card"):
        trump_suit(card)
    with pytest.raises(ValueError, match="card"):
        dealer_chooses_trump(card)
