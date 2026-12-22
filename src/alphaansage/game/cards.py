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


def is_jester(card_id: int) -> bool:
    """Return True if the card is a Jester.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        True if the card is one of the Jesters, otherwise False.
    """
    jester_ids: set[int] = {0, 15, 30, 45}
    return card_id in jester_ids


def is_wizard(card_id: int) -> bool:
    """Return True if the card is a Wizard.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        True if the card is one of the Wizards, otherwise False.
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
    raise NotImplementedError


def parse_card(text: str) -> int:
    """Return the card ID for a string made by card_str.

    Args:
        text: The string form of a card.

    Returns:
        The card ID.

    Raises:
        ValueError: If the text is not a valid card string.
    """
    raise NotImplementedError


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
    raise NotImplementedError


def suit_of(card_id: int) -> Suit | None:
    """Return the suit of a card.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        The card's suit, or None for a Wizard or Jester.

    Raises:
        ValueError: If the card ID is out of range.
    """
    raise NotImplementedError


def card_str(card_id: int) -> str:
    """Return a short, unique string for a card.

    parse_card(card_str(card_id)) gives back the same card ID.

    Args:
        card_id: The card ID, from 0 to NUM_CARDS - 1.

    Returns:
        The card's string form.
    """
    raise NotImplementedError
