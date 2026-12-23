"""Module for the round schedule and dealer rotation.

Seats are numbered 0 to num_players - 1, and "to the left" means the next
seat up, wrapping from the last seat back to seat 0. Rounds are numbered
from 1, and seat 0 deals round 1.
"""

from alphaansage.game.cards import NUM_CARDS

MIN_PLAYERS: int = 3
MAX_PLAYERS: int = 6


def num_rounds(num_players: int) -> int:
    """Return the number of rounds in a game.

    This is NUM_CARDS // num_players: 20, 15, 12 and 10 rounds for 3, 4, 5
    and 6 players.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.

    Returns:
        The number of rounds.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS.
    """
    if MIN_PLAYERS <= num_players <= MAX_PLAYERS:
        return NUM_CARDS // num_players
    else:
        raise ValueError("num_players must be between 3 and 6 inclusive.")


def hand_size(num_players: int, round_number: int) -> int:
    """Return the number of cards dealt to each player in a round.

    Round r deals r cards to each player.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The round, from 1 to num_rounds(num_players).

    Returns:
        The hand size.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, or the round is outside 1 to num_rounds(num_players).
    """
    if (MIN_PLAYERS <= num_players <= MAX_PLAYERS) and (
        1 <= round_number <= num_rounds(num_players)
    ):
        return round_number
    else:
        raise ValueError("Number of players must be in [3, 6] and round number must be valid.")


def dealer(num_players: int, round_number: int) -> int:
    """Return the seat that deals a round.

    Seat 0 deals round 1, and the dealer moves one seat to the left each
    round.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The round, from 1 to num_rounds(num_players).

    Returns:
        The dealer's seat, from 0 to num_players - 1.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, or the round is outside 1 to num_rounds(num_players).
    """
    if (MIN_PLAYERS <= num_players <= MAX_PLAYERS) and (
        1 <= round_number <= num_rounds(num_players)
    ):
        return (round_number - 1) % num_players
    else:
        raise ValueError("Number of players must be in [3, 6] and round number must be valid.")


def first_player(num_players: int, round_number: int) -> int:
    """Return the seat that bids first and leads the first trick of a round.

    This is the seat to the left of the dealer.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The round, from 1 to num_rounds(num_players).

    Returns:
        The first player's seat, from 0 to num_players - 1.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, or the round is outside 1 to num_rounds(num_players).
    """
    return (dealer(num_players, round_number) + 1) % num_players
