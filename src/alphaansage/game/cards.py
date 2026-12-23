"""Module for the Wizard card representations."""

import random
from enum import Enum

NUM_CARDS: int = 60
NUM_JESTERS: int = 4
NUM_WIZARDS: int = 4
NUM_RANKS: int = 13
DECK: tuple[int, ...] = tuple(range(NUM_CARDS))


class Suit(Enum):
    """Enum for the suit colours."""

    RED = 0
    BLUE = 1
    GREEN = 2
    YELLOW = 3


# Each suit owns a block of IDs: offset 0 is a Jester, offsets 1 to NUM_RANKS
# are the ranks, and the last offset is a Wizard.
_BLOCK: int = NUM_RANKS + 2

_SUIT_LETTERS: dict[Suit, str] = {
    Suit.RED: "R",
    Suit.BLUE: "B",
    Suit.GREEN: "G",
    Suit.YELLOW: "Y",
}
_LETTER_SUITS: dict[str, Suit] = {v: k for k, v in _SUIT_LETTERS.items()}


def _check_card_id(card_id: int) -> None:
    """Raise ValueError if the card ID is outside 0 to NUM_CARDS - 1."""
    if not 0 <= card_id < NUM_CARDS:
        raise ValueError(f"Invalid card ID: {card_id}")


def is_jester(card_id: int) -> bool:
    """Return True if the card is a Jester.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        True if the card is one of the Jesters, otherwise False. An
        out-of-range ID gives False and does not raise.
    """
    jester_ids: set[int] = {0, 15, 30, 45}
    return card_id in jester_ids


def is_wizard(card_id: int) -> bool:
    """Return True if the card is a Wizard.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        True if the card is one of the Wizards, otherwise False. An
        out-of-range ID gives False and does not raise.
    """
    wizard_ids: set[int] = {14, 29, 44, 59}
    return card_id in wizard_ids


def make_card(suit: Suit, rank: int) -> int:
    """Return the ID of the suited card with the given suit and rank.

    Args:
        suit: The suit of the card.
        rank: The rank of the card, from 1 to NUM_RANKS.

    Returns:
        The card ID.

    Raises:
        ValueError: If the rank is outside 1 to NUM_RANKS.
    """
    if not 1 <= rank <= NUM_RANKS:
        raise ValueError(f"Invalid rank: {rank}")
    return suit.value * _BLOCK + rank


def parse_card(text: str) -> int:
    """Return the card ID for a string made by card_str.

    Leading zeros in the number are accepted, so "R07" parses as "R7".

    Args:
        text: The string form of a card.

    Returns:
        The card ID.

    Raises:
        ValueError: If the text is not a valid card string.
    """
    letter, number = text[:1], text[1:]
    if number.isascii() and number.isdigit():
        n = int(number)
        if letter == "J" and 1 <= n <= NUM_JESTERS:
            return (n - 1) * _BLOCK
        if letter == "W" and 1 <= n <= NUM_WIZARDS:
            return (n - 1) * _BLOCK + _BLOCK - 1
        if letter in _LETTER_SUITS:
            try:
                return make_card(_LETTER_SUITS[letter], n)
            except ValueError:
                pass
    raise ValueError(f"Not a valid card string: {text!r}")


def rank_of(card_id: int) -> int:
    """Return the rank of a suited card.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        The rank, from 1 to NUM_RANKS.

    Raises:
        ValueError: If the card ID is out of range, or the card is a
            Wizard or Jester (these have no rank).
    """
    _check_card_id(card_id)
    if is_wizard(card_id) or is_jester(card_id):
        raise ValueError(f"Wizards and Jesters have no rank: {card_id}")
    return card_id % _BLOCK


def suit_of(card_id: int) -> Suit | None:
    """Return the suit of a card.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        The card's suit, or None for a Wizard or Jester.

    Raises:
        ValueError: If the card ID is out of range.
    """
    _check_card_id(card_id)
    if is_wizard(card_id) or is_jester(card_id):
        return None
    return Suit(card_id // _BLOCK)


def card_str(card_id: int) -> str:
    """Return a short, unique string for a card.

    parse_card(card_str(card_id)) gives back the same card ID.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        The card's string form, such as "R7", "W2" or "J4".

    Raises:
        ValueError: If the card ID is out of range.
    """
    _check_card_id(card_id)
    if is_jester(card_id):
        return f"J{card_id // _BLOCK + 1}"
    if is_wizard(card_id):
        return f"W{card_id // _BLOCK + 1}"
    suit = suit_of(card_id)
    assert suit is not None
    return f"{_SUIT_LETTERS[suit]}{rank_of(card_id)}"


def shuffled_deck(rng: random.Random) -> list[int]:
    """Return a new list of the full deck in a random order.

    Only the given RNG is used, never the global random state, so the same
    seed always gives the same order.

    Args:
        rng: The random number generator to shuffle with. It is advanced by
            the shuffle.

    Returns:
        A new list holding every card ID once.
    """
    deck = list(DECK)
    rng.shuffle(deck)
    return deck
