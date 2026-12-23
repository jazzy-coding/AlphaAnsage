"""Module for dealing a round and turning up the trump card.

Seats and rounds follow alphaansage.game.rounds: seats are numbered 0 to
num_players - 1, "to the left" means seat + 1 (wrapping round), and rounds are
numbered from 1.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from alphaansage.game.cards import DECK, Suit, is_wizard, suit_of
from alphaansage.game.rounds import first_player, hand_size


@dataclass(frozen=True)
class Deal:
    """The cards dealt for one round.

    Attributes:
        hands: One hand per seat, indexed by seat. Each hand holds its cards in
            the order they were dealt.
        turned_up: The card turned up after the hands are dealt, or None in
            the final round, when every card has been dealt.
    """

    hands: tuple[tuple[int, ...], ...]
    turned_up: int | None


def deal(deck: Sequence[int], num_players: int, round_number: int) -> Deal:
    """Deal a round from the top of a deck, then turn up the next card.

    Cards are dealt one at a time from the front of the deck, starting with
    the player to the dealer's left and going round the table, until every
    player holds hand_size(num_players, round_number) cards. The next card is
    then turned up. If no card is left, nothing is turned up.

    Args:
        deck: The full deck in dealing order, such as from shuffled_deck. It
            is not changed.
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The round, from 1 to num_rounds(num_players).

    Returns:
        The hands and the turned-up card.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, the round is outside 1 to num_rounds(num_players), or
            the deck does not hold every card ID exactly once.
    """
    size = hand_size(num_players, round_number)
    if sorted(deck) != list(DECK):
        raise ValueError("The deck must hold every card ID exactly once.")

    start = first_player(num_players, round_number)
    hands: list[list[int]] = [[] for _ in range(num_players)]
    for i in range(num_players * size):
        hands[(start + i) % num_players].append(deck[i])

    used = num_players * size
    turned_up = deck[used] if used < len(deck) else None
    return Deal(hands=tuple(tuple(hand) for hand in hands), turned_up=turned_up)


def dealer_chooses_trump(turned_up: int | None) -> bool:
    """Return True if the dealer must choose the trump suit.

    This is the case only when a Wizard is turned up.

    Args:
        turned_up: The turned-up card, or None if no card was turned up.

    Returns:
        True for a Wizard, otherwise False.

    Raises:
        ValueError: If the card ID is out of range.
    """
    if turned_up is None:
        return False
    suit_of(turned_up)  # Raises for an out-of-range card ID.
    return is_wizard(turned_up)


def trump_suit(turned_up: int | None, chosen: Suit | None = None) -> Suit | None:
    """Return the trump suit for a round.

    A suited card makes its own suit trump. A Jester, or no turned-up card in
    the final round, means there is no trump. A Wizard means the dealer
    chooses the trump suit, which is passed as chosen.

    Args:
        turned_up: The turned-up card, or None if no card was turned up.
        chosen: The suit the dealer chose. Give it when a Wizard is turned up,
            and only then.

    Returns:
        The trump suit, or None if there is no trump.

    Raises:
        ValueError: If the card ID is out of range, a Wizard is turned up and
            no suit is chosen, or a suit is chosen when no Wizard is turned up.
    """
    if dealer_chooses_trump(turned_up):
        if chosen is None:
            raise ValueError("A Wizard is turned up, so the dealer must choose a trump suit.")
        return chosen
    if chosen is not None:
        raise ValueError("A trump suit can only be chosen when a Wizard is turned up.")
    if turned_up is None:
        return None
    return suit_of(turned_up)
