"""Module for scoring a round from each player's bid and tricks taken.

A player who takes exactly the number of tricks they bid scores 20 points plus
10 per trick taken, so an exact bid of zero is worth 20. A player who misses
their bid, by taking too many or too few tricks, loses 10 points per trick of
difference.
"""

from alphaansage.game.bidding import Bid


def round_score(bid: Bid, tricks_taken: int) -> int:
    """Return a player's score for one round.

    An exact bid scores 20 + 10 * tricks_taken. A missed bid scores
    -10 * abs(bid - tricks_taken), whether the player took too many tricks or
    too few.

    Args:
        bid: The number of tricks the player bid, 0 or more.
        tricks_taken: The number of tricks the player took, 0 or more.

    Returns:
        The points scored this round, which is negative for a missed bid.

    Raises:
        ValueError: If the bid or the tricks taken is negative.
    """
    if bid < 0:
        raise ValueError("bids cannot be negative")

    if tricks_taken < 0:
        raise ValueError("tricks taken cannot be negative")

    return (20 + (tricks_taken * 10)) if bid == tricks_taken else (-10 * abs(bid - tricks_taken))
