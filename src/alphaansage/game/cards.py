"""Module for the Wizard card representations."""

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

_MASK64: int = 2**64 - 1

# The amount SplitMix64 adds to its state for each output.
_SPLITMIX_STEP: int = 0x9E3779B97F4A7C15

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


def mix64(value: int) -> int:
    """Scramble a 64-bit integer: the output function of SplitMix64.

    Every input gives a different output, and inputs that differ by a single
    bit give unrelated-looking ones, so it also turns small numbers such as
    seeds into good shuffle keys.

    Args:
        value: The integer to scramble. Only its low 64 bits are used, so a
            negative number counts as its two's complement.

    Returns:
        The scrambled integer, from 0 to 2**64 - 1.
    """
    value &= _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def shuffled_deck(key: int) -> list[int]:
    """Return a new list of the full deck in the order fixed by a key.

    This is a Fisher-Yates shuffle, from the last card down, driven by the
    SplitMix64 generator started at the key: each step swaps card i with card
    (next output) % (i + 1). It uses only 64-bit integer arithmetic, so the
    fast engine can compile the same shuffle and deal the same cards. The
    order for a key must therefore never change. The bias from taking a
    64-bit output modulo at most 60 is below 1 in 10**17.

    Args:
        key: The shuffle key. Only its low 64 bits are used.

    Returns:
        A new list holding every card ID once.
    """
    deck = list(DECK)
    for i in range(NUM_CARDS - 1, 0, -1):
        key += _SPLITMIX_STEP
        j = mix64(key) % (i + 1)
        deck[i], deck[j] = deck[j], deck[i]
    return deck
