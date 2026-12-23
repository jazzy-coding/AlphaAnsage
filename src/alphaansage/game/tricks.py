"""Module for playing tricks: the led suit, legal plays and the trick winner.

A trick is the cards played so far, in the order they were played. The led
suit is set by the first suited card, so Jesters led before it are skipped. If
a Wizard is played before any suited card, the trick has no led suit.

A player holding a card of the led suit must play one, but Wizards and Jesters
may always be played instead. Trump has no effect on which cards are legal.

The first Wizard wins a trick. Otherwise the highest trump wins, or failing
that the highest card of the led suit. A trick of only Jesters goes to the
first Jester.
"""

from collections.abc import Sequence

from alphaansage.game.cards import NUM_CARDS, Suit, is_jester, is_wizard, rank_of, suit_of
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS


def _check_cards(cards: Sequence[int]) -> None:
    """Raise ValueError if any card ID is out of range or appears twice."""
    for card in cards:
        if not 0 <= card < NUM_CARDS:
            raise ValueError(f"Invalid card ID: {card}")
    if len(set(cards)) != len(cards):
        raise ValueError("A card appears more than once.")


def _check_trick(trick: Sequence[int]) -> None:
    """Raise ValueError if the trick is not a valid trick in progress."""
    if len(trick) >= MAX_PLAYERS:
        raise ValueError(f"A trick in progress holds fewer than {MAX_PLAYERS} cards.")
    _check_cards(trick)


def _first_led_suit(trick: Sequence[int]) -> Suit | None:
    """Return the led suit of a trick without checking it; see led_suit."""
    for card in trick:
        if is_jester(card):
            continue
        # The first card that is not a Jester decides: a Wizard has no suit,
        # so suit_of gives None and the trick has no led suit.
        return suit_of(card)
    return None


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
    _check_trick(trick)
    return _first_led_suit(trick)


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
    if not hand:
        raise ValueError("The hand must hold at least one card.")
    _check_cards([*hand, *trick])

    suit = led_suit(trick)
    if suit is None or all(suit_of(card) != suit for card in hand):
        return tuple(hand)
    # Wizards and Jesters have no suit, so suit_of gives None for them and
    # they stay legal alongside the cards of the led suit.
    return tuple(card for card in hand if suit_of(card) in (suit, None))


def trick_winner(trick: Sequence[int], leader: int, trump: Suit | None) -> int:
    """Return the seat that wins a completed trick.

    The first Wizard played wins. With no Wizard, the highest trump wins, and
    with no trump played either, the highest card of the led suit wins. Cards
    of any other suit never win, whatever their rank. If every card is a
    Jester, the first Jester wins.

    Args:
        trick: The cards of the completed trick, in the order they were
            played, one per player. It is not changed.
        leader: The seat that led the trick, from 0 to len(trick) - 1. Seats
            follow the order of play, so trick[i] was played by seat
            (leader + i) % len(trick).
        trump: The trump suit for the round, or None if there is no trump.

    Returns:
        The winning seat, from 0 to len(trick) - 1.

    Raises:
        ValueError: If the trick holds fewer than MIN_PLAYERS or more than
            MAX_PLAYERS cards, any card ID is out of range, the trick holds a
            card more than once, or the leader is outside 0 to len(trick) - 1.
    """
    if not MIN_PLAYERS <= len(trick) <= MAX_PLAYERS:
        raise ValueError("trick length is not in a valid range.")

    _check_cards(trick)

    if not 0 <= leader < len(trick):
        raise ValueError("leader is not in a valid range")

    # A completed trick may hold MAX_PLAYERS cards, which led_suit rejects.
    led = _first_led_suit(trick)

    def strength(position: int) -> tuple[int, int]:
        card = trick[position]
        if is_wizard(card):
            return (3, 0)
        # Check for Jesters before comparing suits: suit_of gives None for
        # them, which would match a trump or led suit of None.
        if is_jester(card):
            return (0, 0)
        suit = suit_of(card)
        if suit == trump:
            return (2, rank_of(card))
        if suit == led:
            return (1, rank_of(card))
        return (0, 0)

    # max keeps the first of equal keys, so the first Wizard wins, and a
    # trick of only Jesters goes to the first Jester.
    winner = max(range(len(trick)), key=strength)
    return (leader + winner) % len(trick)
