"""Module for the action encoding shared by the engine, masks and policy heads.

Every decision a player makes has one fixed integer ID, from 0 to
NUM_ACTIONS - 1:

    ======  =====================  ==============================
    IDs     Action                 Encoding
    ======  =====================  ==============================
    0-59    play a card            CARD_OFFSET + card ID
    60-80   bid 0 to MAX_BID       BID_OFFSET + tricks
    81-84   choose the trump suit  TRUMP_OFFSET + Suit.value
    ======  =====================  ==============================

Cards come first so a card action's ID is the card's ID. The bid range is
sized for the largest hand (the final round with 3 players); in smaller hands
the action mask rules out the bids that are too high.

The 4 Wizards and the 4 Jesters each keep their own action ID, though which
copy is played makes no difference. The action mask, not this encoding,
removes the duplicates by allowing only the lowest-ID copy in the hand.
"""

from dataclasses import dataclass

from alphaansage.game.cards import NUM_CARDS, Suit
from alphaansage.game.rounds import MIN_PLAYERS

MAX_BID: int = NUM_CARDS // MIN_PLAYERS
NUM_BIDS: int = MAX_BID + 1
NUM_TRUMP_CHOICES: int = len(Suit)

CARD_OFFSET: int = 0
BID_OFFSET: int = CARD_OFFSET + NUM_CARDS
TRUMP_OFFSET: int = BID_OFFSET + NUM_BIDS
NUM_ACTIONS: int = TRUMP_OFFSET + NUM_TRUMP_CHOICES


@dataclass(frozen=True)
class PlayCard:
    """Play a card from the hand."""

    card: int
    """The card ID, from 0 to NUM_CARDS - 1."""


@dataclass(frozen=True)
class PlaceBid:
    """Bid a number of tricks."""

    tricks: int
    """The number of tricks bid, from 0 to MAX_BID."""


@dataclass(frozen=True)
class ChooseTrump:
    """Choose the trump suit, as the dealer does when a Wizard is turned up."""

    suit: Suit
    """The suit chosen as trump."""


type Action = PlayCard | PlaceBid | ChooseTrump
"""Any decision a player can make."""


def encode_action(action: Action) -> int:
    """Return the integer ID of an action.

    decode_action(encode_action(action)) gives back an equal action.

    Args:
        action: The action to encode.

    Returns:
        The action ID, from 0 to NUM_ACTIONS - 1.

    Raises:
        ValueError: If a PlayCard's card is outside 0 to NUM_CARDS - 1, or a
            PlaceBid's tricks is outside 0 to MAX_BID.
    """
    match action:
        case PlayCard(card):
            if not 0 <= card < NUM_CARDS:
                raise ValueError(f"Invalid card ID: {card}")
            return CARD_OFFSET + card
        case PlaceBid(tricks):
            if not 0 <= tricks <= MAX_BID:
                raise ValueError(f"Invalid bid: {tricks}")
            return BID_OFFSET + tricks
        case ChooseTrump(suit):
            return TRUMP_OFFSET + suit.value


def decode_action(action_id: int) -> Action:
    """Return the action with the given integer ID.

    encode_action(decode_action(action_id)) gives back the same ID.

    Args:
        action_id: The action ID, from 0 to NUM_ACTIONS - 1.

    Returns:
        The action.

    Raises:
        ValueError: If the action ID is outside 0 to NUM_ACTIONS - 1.
    """
    if not 0 <= action_id < NUM_ACTIONS:
        raise ValueError(f"Invalid action ID: {action_id}")
    if action_id < BID_OFFSET:
        return PlayCard(action_id - CARD_OFFSET)
    if action_id < TRUMP_OFFSET:
        return PlaceBid(action_id - BID_OFFSET)
    return ChooseTrump(Suit(action_id - TRUMP_OFFSET))
