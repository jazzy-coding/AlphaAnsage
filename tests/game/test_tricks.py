"""Unit tests for alphaansage.game.tricks.

The led suit is set by the first suited card, so leading Jesters are skipped. A
Wizard played before any suited card means the trick has no led suit. A player
holding the led suit must follow it, but Wizards and Jesters can always be
played. A Wizard played after a suited card does not remove the duty to follow.
"""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage.game.cards import DECK, Suit, is_jester, is_wizard, parse_card, suit_of
from alphaansage.game.rounds import MAX_PLAYERS
from alphaansage.game.tricks import led_suit, legal_plays

MAX_HAND = len(DECK) // 3  # The largest hand: the final round with 3 players.


def cards(text: str) -> tuple[int, ...]:
    """Return the card IDs for space-separated card strings, such as "R7 W1"."""
    return tuple(parse_card(word) for word in text.split())


@st.composite
def hand_and_trick(draw: st.DrawFn) -> tuple[list[int], list[int]]:
    """Draw a non-empty hand and a trick in progress, sharing no cards."""
    deck = draw(st.permutations(DECK))
    trick_len = draw(st.integers(0, MAX_PLAYERS - 1))
    hand_len = draw(st.integers(1, MAX_HAND))
    trick = list(deck[:trick_len])
    hand = list(deck[trick_len : trick_len + hand_len])
    return hand, trick


tricks = hand_and_trick().map(lambda case: case[1])


# --------------------------------------------------------------- led suit
@pytest.mark.parametrize(
    ("trick", "expected"),
    [
        pytest.param("", None, id="empty-trick"),
        pytest.param("R5", Suit.RED, id="suited-lead"),
        pytest.param("R5 B3", Suit.RED, id="later-suits-ignored"),
        pytest.param("J1", None, id="jester-lead"),
        pytest.param("J1 J2", None, id="only-jesters"),
        pytest.param("J1 B3", Suit.BLUE, id="jester-skipped"),
        pytest.param("J1 J2 G9", Suit.GREEN, id="two-jesters-skipped"),
        pytest.param("W1", None, id="wizard-lead"),
        pytest.param("W1 R5", None, id="wizard-before-suited"),
        pytest.param("J1 W1 R5", None, id="jester-then-wizard"),
        pytest.param("R5 W1", Suit.RED, id="wizard-after-suited"),
        pytest.param("R5 W1 B3", Suit.RED, id="wizard-after-suited-then-other-suit"),
        pytest.param("J1 Y2 W2 J3 B7", Suit.YELLOW, id="mixed-five-cards"),
    ],
)
def test_led_suit(trick: str, expected: Suit | None) -> None:
    assert led_suit(cards(trick)) == expected


@given(tricks)
def test_led_suit_is_decided_by_first_non_jester(trick: list[int]) -> None:
    deciding = next((card for card in trick if not is_jester(card)), None)
    expected = None if deciding is None else suit_of(deciding)
    assert led_suit(trick) == expected


@given(tricks)
def test_led_suit_does_not_change_the_trick(trick: list[int]) -> None:
    before = list(trick)
    led_suit(trick)
    assert trick == before


def test_led_suit_accepts_a_list() -> None:
    assert led_suit(list(cards("J1 B3"))) == led_suit(cards("J1 B3"))


# --------------------------------------------------------------- legal plays
@pytest.mark.parametrize(
    ("hand", "trick", "expected"),
    [
        # Following suit.
        pytest.param("R3 R9 B2 G5", "R7", "R3 R9", id="must-follow"),
        pytest.param("R3 B2 W1 J2", "R7", "R3 W1 J2", id="follow-or-special"),
        pytest.param("R1 R13", "R7", "R1 R13", id="rank-does-not-matter"),
        pytest.param("R3", "R7", "R3", id="single-card-follows"),
        pytest.param("J2 R9 B2 R3", "R7", "J2 R9 R3", id="keeps-hand-order"),
        # Void in the led suit.
        pytest.param("B2 G5 Y11", "R7", "B2 G5 Y11", id="void-any-card"),
        pytest.param("B2 W1 J2", "R7", "B2 W1 J2", id="void-with-specials"),
        pytest.param("B2 G5", "R7 B9", "B2 G5", id="later-suit-not-led"),
        # Leading the trick.
        pytest.param("R3 B2 W1", "", "R3 B2 W1", id="leading-any-card"),
        # Jesters led.
        pytest.param("B2 G5 W1", "J1 G9", "G5 W1", id="jester-skipped-then-follow"),
        pytest.param("R3 B2", "J1 J2", "R3 B2", id="only-jesters-led"),
        pytest.param("R3 B2", "J1", "R3 B2", id="single-jester-led"),
        # Wizard before any suited card.
        pytest.param("R3 B2", "W1", "R3 B2", id="wizard-led"),
        pytest.param("R3 B2 G5", "W1 R7", "R3 B2 G5", id="wizard-led-then-suited"),
        pytest.param("R3 B2", "J1 W1 R7", "R3 B2", id="jester-then-wizard-led"),
        # Wizard after a suited card.
        pytest.param("R3 B2", "R7 W1", "R3", id="wizard-after-suited"),
        pytest.param("R3 B2", "R7 W1 B9", "R3", id="wizard-after-suited-then-other-suit"),
        pytest.param("R3 B2 J1", "J2 R7 W1", "R3 J1", id="jester-suited-wizard"),
        # Only Wizards and Jesters in hand.
        pytest.param("W1 W2", "R7", "W1 W2", id="only-wizards"),
        pytest.param("J1 J2", "R7", "J1 J2", id="only-jesters"),
        pytest.param("W1 J2", "R7", "W1 J2", id="wizards-and-jesters"),
        pytest.param("W1 J1", "", "W1 J1", id="wizards-and-jesters-leading"),
        pytest.param("W2 J2", "W1", "W2 J2", id="wizards-and-jesters-after-wizard"),
        pytest.param("W2", "J1", "W2", id="single-wizard-after-jester"),
    ],
)
def test_legal_plays(hand: str, trick: str, expected: str) -> None:
    assert legal_plays(cards(hand), cards(trick)) == cards(expected)


@given(hand_and_trick())
def test_legal_plays_are_a_non_empty_part_of_the_hand(case: tuple[list[int], list[int]]) -> None:
    hand, trick = case
    legal = legal_plays(hand, trick)
    assert legal
    assert legal == tuple(card for card in hand if card in legal)


@given(hand_and_trick())
def test_wizards_and_jesters_are_always_legal(case: tuple[list[int], list[int]]) -> None:
    hand, trick = case
    legal = legal_plays(hand, trick)
    for card in hand:
        if is_wizard(card) or is_jester(card):
            assert card in legal


@given(hand_and_trick())
def test_any_card_is_legal_without_a_led_suit(case: tuple[list[int], list[int]]) -> None:
    hand, trick = case
    if led_suit(trick) is None:
        assert legal_plays(hand, trick) == tuple(hand)


@given(hand_and_trick())
def test_any_card_is_legal_when_void_in_led_suit(case: tuple[list[int], list[int]]) -> None:
    hand, trick = case
    suit = led_suit(trick)
    if all(suit_of(card) != suit for card in hand):
        assert legal_plays(hand, trick) == tuple(hand)


@given(hand_and_trick())
def test_must_follow_when_holding_led_suit(case: tuple[list[int], list[int]]) -> None:
    hand, trick = case
    suit = led_suit(trick)
    if suit is not None and any(suit_of(card) == suit for card in hand):
        expected = tuple(card for card in hand if suit_of(card) in (suit, None))
        assert legal_plays(hand, trick) == expected


@given(hand_and_trick())
def test_legal_plays_does_not_change_its_inputs(case: tuple[list[int], list[int]]) -> None:
    hand, trick = case
    hand_before, trick_before = list(hand), list(trick)
    legal_plays(hand, trick)
    assert hand == hand_before
    assert trick == trick_before


def test_legal_plays_accepts_lists() -> None:
    hand, trick = cards("R3 B2 W1"), cards("R7")
    assert legal_plays(list(hand), list(trick)) == legal_plays(hand, trick)


# --------------------------------------------------------------- validation
@pytest.mark.parametrize("bad", [-1, len(DECK), 100])
def test_rejects_out_of_range_cards(bad: int) -> None:
    with pytest.raises(ValueError, match="card"):
        led_suit([bad])
    with pytest.raises(ValueError, match="card"):
        legal_plays([bad], [])
    with pytest.raises(ValueError, match="card"):
        legal_plays(cards("R3"), [bad])


def test_rejects_empty_hand() -> None:
    with pytest.raises(ValueError, match="hand"):
        legal_plays([], cards("R7"))


def test_rejects_card_twice_in_trick() -> None:
    with pytest.raises(ValueError, match="card"):
        led_suit(cards("R7 R7"))
    with pytest.raises(ValueError, match="card"):
        legal_plays(cards("R3"), cards("R7 R7"))


def test_rejects_card_twice_in_hand() -> None:
    with pytest.raises(ValueError, match="card"):
        legal_plays(cards("R3 R3"), cards("R7"))


def test_rejects_card_in_hand_and_trick() -> None:
    with pytest.raises(ValueError, match="card"):
        legal_plays(cards("R3 R7"), cards("R7"))


def test_rejects_full_trick() -> None:
    trick = cards("R1 R2 R3 R4 R5 R6")
    assert len(trick) == MAX_PLAYERS
    with pytest.raises(ValueError, match="trick"):
        led_suit(trick)
    with pytest.raises(ValueError, match="trick"):
        legal_plays(cards("B2"), trick)


@given(tricks)
def test_accepts_any_trick_shorter_than_max_players(trick: list[int]) -> None:
    led_suit(trick)
