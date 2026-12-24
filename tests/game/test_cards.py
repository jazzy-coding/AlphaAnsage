"""Unit tests for alphaansage.game.cards."""

import random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage.game.cards import (
    DECK,
    NUM_CARDS,
    NUM_JESTERS,
    NUM_RANKS,
    NUM_WIZARDS,
    Suit,
    card_str,
    is_jester,
    is_wizard,
    make_card,
    parse_card,
    rank_of,
    shuffled_deck,
    suit_of,
)

SPECIALS = [c for c in DECK if is_wizard(c) or is_jester(c)]
SUITED = [c for c in DECK if c not in SPECIALS]


# --------------------------------------------------------------- deck composition
def test_deck_has_60_cards() -> None:
    assert NUM_CARDS == 60
    assert len(DECK) == NUM_CARDS


def test_card_ids_are_contiguous_from_zero() -> None:
    assert sorted(DECK) == list(range(NUM_CARDS))


def test_deck_is_immutable() -> None:
    assert isinstance(DECK, tuple)


def test_deck_composition() -> None:
    assert len(Suit) == 4
    assert NUM_RANKS == 13
    assert NUM_WIZARDS == 4
    assert NUM_JESTERS == 4
    assert sum(is_wizard(c) for c in DECK) == NUM_WIZARDS
    assert sum(is_jester(c) for c in DECK) == NUM_JESTERS
    assert len(SUITED) == len(Suit) * NUM_RANKS


def test_no_card_is_both_wizard_and_jester() -> None:
    assert not any(is_wizard(c) and is_jester(c) for c in DECK)


@pytest.mark.parametrize("suit", list(Suit))
def test_each_suit_has_ranks_1_to_13_exactly_once(suit: Suit) -> None:
    ranks = sorted(rank_of(c) for c in SUITED if suit_of(c) == suit)
    assert ranks == list(range(1, NUM_RANKS + 1))


# --------------------------------------------------------------- special cards
@pytest.mark.parametrize("card", SPECIALS)
def test_special_cards_have_no_suit(card: int) -> None:
    assert suit_of(card) is None


@pytest.mark.parametrize("card", SPECIALS)
def test_rank_of_special_card_raises(card: int) -> None:
    with pytest.raises(ValueError, match="rank"):
        rank_of(card)


@pytest.mark.parametrize("card", SUITED)
def test_suited_cards_are_not_special(card: int) -> None:
    assert suit_of(card) is not None
    assert not is_wizard(card)
    assert not is_jester(card)


# --------------------------------------------------------------- construction
@pytest.mark.parametrize("suit", list(Suit))
@pytest.mark.parametrize("rank", list(range(1, NUM_RANKS + 1)))
def test_make_card_round_trips(suit: Suit, rank: int) -> None:
    card = make_card(suit, rank)
    assert suit_of(card) == suit
    assert rank_of(card) == rank


def test_make_card_gives_distinct_ids() -> None:
    cards = {make_card(s, r) for s in Suit for r in range(1, NUM_RANKS + 1)}
    assert cards == set(SUITED)


@pytest.mark.parametrize("rank", [0, 14, -1])
def test_make_card_rejects_invalid_rank(rank: int) -> None:
    with pytest.raises(ValueError, match="rank"):
        make_card(Suit(0), rank)


# --------------------------------------------------------------- invalid ids
@pytest.mark.parametrize("card", [-1, NUM_CARDS, 1000])
def test_out_of_range_card_id_raises(card: int) -> None:
    with pytest.raises(ValueError, match="card"):
        suit_of(card)
    with pytest.raises(ValueError, match="card"):
        rank_of(card)


# --------------------------------------------------------------- string form
def test_card_strings_are_unique() -> None:
    strings = [card_str(c) for c in DECK]
    assert len(set(strings)) == NUM_CARDS


@pytest.mark.parametrize("card", list(DECK))
def test_card_str_round_trips(card: int) -> None:
    assert parse_card(card_str(card)) == card


@pytest.mark.parametrize("text", ["", "XYZ", "not a card"])
def test_parse_card_rejects_garbage(text: str) -> None:
    with pytest.raises(ValueError, match="card"):
        parse_card(text)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("R0", id="suit-rank-0"),
        pytest.param("B14", id="suit-rank-above-13"),
        pytest.param("Y99", id="suit-rank-far-above-13"),
        pytest.param("W0", id="wizard-0"),
        pytest.param("W5", id="wizard-5"),
        pytest.param("J0", id="jester-0"),
        pytest.param("J5", id="jester-5"),
    ],
)
def test_parse_card_rejects_numbers_out_of_range(text: str) -> None:
    with pytest.raises(ValueError, match="Not a valid card string"):
        parse_card(text)


@given(st.text())
def test_parse_card_returns_a_deck_card_or_raises(text: str) -> None:
    try:
        card = parse_card(text)
    except ValueError:
        return
    assert card in DECK
    assert card_str(card) == text[0] + str(int(text[1:]))


# --------------------------------------------------------------- shuffling
@pytest.mark.parametrize("seed", [0, 1, 42, 2**32 + 7])
def test_same_seed_gives_same_order(seed: int) -> None:
    assert shuffled_deck(random.Random(seed)) == shuffled_deck(random.Random(seed))


@pytest.mark.parametrize("seed", [0, 1, 42, 2**32 + 7])
def test_shuffle_is_a_permutation_of_the_deck(seed: int) -> None:
    deck = shuffled_deck(random.Random(seed))
    assert len(deck) == NUM_CARDS
    assert sorted(deck) == list(DECK)


def test_shuffle_changes_the_order() -> None:
    assert shuffled_deck(random.Random(0)) != list(DECK)


def test_different_seeds_give_different_orders() -> None:
    orders = {tuple(shuffled_deck(random.Random(seed))) for seed in range(10)}
    assert len(orders) == 10


def test_shuffle_advances_the_rng() -> None:
    rng = random.Random(0)
    assert shuffled_deck(rng) != shuffled_deck(rng)


def test_shuffle_returns_a_fresh_list() -> None:
    first = shuffled_deck(random.Random(0))
    first.clear()
    assert shuffled_deck(random.Random(0))
    assert len(DECK) == NUM_CARDS


def test_shuffle_ignores_global_random_state() -> None:
    random.seed(1)
    a = shuffled_deck(random.Random(0))
    random.seed(2)
    b = shuffled_deck(random.Random(0))
    assert a == b


def test_shuffle_does_not_touch_global_random_state() -> None:
    random.seed(0)
    state = random.getstate()
    shuffled_deck(random.Random(1))
    assert random.getstate() == state


def test_shuffle_requires_an_rng() -> None:
    with pytest.raises(TypeError):
        shuffled_deck()  # type: ignore[call-arg]
