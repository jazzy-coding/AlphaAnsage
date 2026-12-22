"""Module for the Wizard card representations."""

from enum import Enum

NUM_CARDS: int = 60
NUM_JESTERS: int = 4
NUM_WIZARDS: int = 4
NUM_RANKS: int = 13
DECK: tuple[int, ...] = tuple(range(NUM_CARDS))


class Suit(Enum):
    """Enum for the suit colours."""
    RED = "red"
    BLUE = "blue"
    GREEN = "green"
    YELLOW = "yellow"

def is_jester(card_id: int):
    raise NotImplementedError

def is_wizard(card_id: int):
    raise NotImplementedError

def make_card(card_id: int):
    raise NotImplementedError

def parse_card(card_id: int):
    raise NotImplementedError

def rank_of(card_id: int):
    raise NotImplementedError

def suit_of(card_id: int):
    raise NotImplementedError

def card_str(card_id: int):
    raise NotImplementedError
