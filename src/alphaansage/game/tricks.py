"""Module for playing tricks: the led suit and the cards a player may play.

A trick is the cards played so far, in the order they were played. The led
suit is set by the first suited card, so Jesters led before it are skipped. If
a Wizard is played before any suited card, the trick has no led suit.

A player holding a card of the led suit must play one, but Wizards and Jesters
may always be played instead. Trump has no effect on which cards are legal.
"""

from collections.abc import Sequence

from alphaansage.game.cards import Suit


def led_suit(trick: Sequence[int]) -> Suit | None:
    """Return the suit players must follow in a trick.

    Jesters are skipped. The first card that is not a Jester decides: a
    suited card sets the led suit, and a Wizard means the trick has no led
    suit, whatever is played after it.

    Args:
        trick: The cards played so far this trick, in the order they were
            played. It is not changed.

    Returns:
        The led suit, or None if no suited card has been played yet or a
        Wizard was played before any suited card.

    Raises:
        ValueError: If any card ID is out of range, the trick holds a card
            more than once, or the trick holds MAX_PLAYERS or more cards.
    """
    raise NotImplementedError


def legal_plays(hand: Sequence[int], trick: Sequence[int]) -> tuple[int, ...]:
    """Return the cards a player may play to a trick.

    If the trick has a led suit and the hand holds a card of that suit, the
    legal plays are the cards of the led suit plus any Wizards and Jesters.
    Otherwise every card in the hand is legal.

    Args:
        hand: The cards the player holds. It is not changed.
        trick: The cards played so far this trick, in the order they were
            played. It is not changed.

    Returns:
        The legal cards, in the order they appear in the hand. Never empty.

    Raises:
        ValueError: If the hand is empty, any card ID is out of range, a card
            appears more than once across the hand and the trick, or the trick
            holds MAX_PLAYERS or more cards.
    """
    raise NotImplementedError
