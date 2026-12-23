"""Module for the bidding rules: legal bids and bidding order.

Seats and rounds follow alphaansage.game.rounds: seats are numbered 0 to
num_players - 1, "to the left" means seat + 1 (wrapping round), and rounds are
numbered from 1.

Under the standard rules there is no limit on the sum of the bids. The house
rule that stops the bids adding up to the number of tricks is not used (yet!).
"""

from collections.abc import Sequence

from alphaansage.game.rounds import first_player, hand_size

type Bid = int
"""A number of tricks a player bids to win, from 0 to the round number."""


def legal_bids(num_players: int, round_number: int) -> tuple[Bid, ...]:
    """Return the bids a player may make in a round.

    In round r a player may bid any number of tricks from 0 to r inclusive.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The round, from 1 to num_rounds(num_players).

    Returns:
        The legal bids, in ascending order.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, or the round is outside 1 to num_rounds(num_players).
    """
    return tuple(range(hand_size(num_players, round_number) + 1))


def is_legal_bid(num_players: int, round_number: int, bid: Bid) -> bool:
    """Return True if a bid is legal in a round.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The round, from 1 to num_rounds(num_players).
        bid: The number of tricks bid.

    Returns:
        True if the bid is from 0 to round_number inclusive, otherwise False.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, or the round is outside 1 to num_rounds(num_players).
    """
    return bid in legal_bids(num_players, round_number)


def bidding_order(num_players: int, round_number: int) -> tuple[int, ...]:
    """Return the seats in the order they bid in a round.

    Bidding starts with the player to the dealer's left and goes round the
    table once, so every seat bids exactly once and the dealer bids last.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The round, from 1 to num_rounds(num_players).

    Returns:
        Every seat once, in bidding order.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, or the round is outside 1 to num_rounds(num_players).
    """
    start = first_player(num_players, round_number)
    return tuple((start + i) % num_players for i in range(num_players))


def next_bidder(num_players: int, round_number: int, bids: Sequence[Bid]) -> int | None:
    """Return the seat that bids next, given the bids made so far.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The round, from 1 to num_rounds(num_players).
        bids: The bids made so far this round, in bidding order. It is not
            changed.

    Returns:
        The seat to bid next, or None once every seat has bid.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, the round is outside 1 to num_rounds(num_players),
            more bids have been made than there are players, or any bid made
            is not legal in the round.
    """
    bid_order = bidding_order(num_players, round_number)

    if len(bids) > len(bid_order):
        raise ValueError("More bids have been made than there are players.")
    if not all(is_legal_bid(num_players, round_number, bid) for bid in bids):
        raise ValueError("Every bid must be from 0 to the round number.")

    if len(bid_order) == len(bids):
        return None
    else:
        return bid_order[len(bids)]
