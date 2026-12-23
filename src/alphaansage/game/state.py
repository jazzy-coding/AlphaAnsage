"""Module for the full state of a game, including hidden information.

A GameState holds everything about a game at one moment: every hand, the
undealt cards, the bids, the tricks and the scores. Agents must not see it
directly; they get an information state for their own seat instead.

States are immutable (frozen dataclasses of tuples), so search can keep and
branch from any state safely, and equal states hash equally.

Seats and rounds follow alphaansage.game.rounds: seats are numbered 0 to
num_players - 1, "to the left" means seat + 1 (wrapping round), and rounds are
numbered from 1. Every per-seat tuple is indexed by seat.

A round moves through the phases in order:

    ============  ==============================================
    Phase         What happens
    ============  ==============================================
    CHOOSE_TRUMP  the dealer picks trump (only if a Wizard is up)
    BID           every seat bids once, left of the dealer first
    PLAY          the tricks are played
    FINISHED      the final round has been scored; no one acts
    ============  ==============================================
"""

import random
from dataclasses import dataclass
from enum import Enum

from alphaansage.game.bidding import Bid, bidding_order, is_legal_bid
from alphaansage.game.cards import DECK, Suit, is_wizard, shuffled_deck
from alphaansage.game.dealing import deal, dealer_chooses_trump, trump_suit
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, dealer, first_player, num_rounds


class Phase(Enum):
    """The stage of the game, which decides what kind of action comes next."""

    CHOOSE_TRUMP = 0
    BID = 1
    PLAY = 2
    FINISHED = 3


@dataclass(frozen=True)
class Trick:
    """A trick, in progress or completed.

    Attributes:
        leader: The seat that led the trick.
        cards: The cards played so far, in the order they were played, so
            cards[i] was played by seat (leader + i) % num_players.
    """

    leader: int
    cards: tuple[int, ...]


@dataclass(frozen=True)
class GameState:
    """The complete state of a game, including hidden information.

    Attributes:
        seed: The game seed. Each round's deal is derived from it.
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        round_number: The current round, from 1 to num_rounds(num_players).
        dealer: The seat that deals the current round.
        phase: The current phase.
        hands: The cards each seat holds, indexed by seat.
        undealt: The cards left in the deck after dealing and turning up a
            card. Hidden from every player.
        turned_up: The card turned up this round, or None in the final round.
        trump: The trump suit, or None if there is no trump or the dealer has
            yet to choose it.
        bids: Each seat's bid this round, indexed by seat, or None for a seat
            that has not bid yet.
        current_trick: The trick being played, or None outside the PLAY phase.
        trick_history: The tricks completed this round, oldest first.
        tricks_won: The tricks each seat has won this round, indexed by seat.
        scores: Each seat's total score from the rounds scored so far,
            indexed by seat.
        to_act: The seat that acts next, or None once the game is FINISHED.
    """

    seed: int
    num_players: int
    round_number: int
    dealer: int
    phase: Phase
    hands: tuple[tuple[int, ...], ...]
    undealt: tuple[int, ...]
    turned_up: int | None
    trump: Suit | None
    bids: tuple[Bid | None, ...]
    current_trick: Trick | None
    trick_history: tuple[Trick, ...]
    tricks_won: tuple[int, ...]
    scores: tuple[int, ...]
    to_act: int | None


def new_game(num_players: int, seed: int) -> GameState:
    """Return the state at the start of a new game, with round 1 dealt.

    Seat 0 deals round 1. If the turned-up card is a Wizard the game starts in
    the CHOOSE_TRUMP phase with the dealer to act. Otherwise trump is set from
    the turned-up card and the game starts in the BID phase with the seat left
    of the dealer to act. Every bid is None, no tricks have been played and
    every score is 0.

    The deal depends only on the seed, so the same seed always gives the same
    state, and only the given seed is used, never the global random state.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        seed: The game seed. Any int is allowed.

    Returns:
        The initial state.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS.
    """
    raise NotImplementedError


def validate_state(state: GameState) -> None:
    """Check that a state is internally consistent.

    These invariants are checked:

    - The player count is from MIN_PLAYERS to MAX_PLAYERS, the round is from
      1 to num_rounds(num_players), and the dealer is
      dealer(num_players, round_number).
    - hands, bids, tricks_won and scores each have one entry per seat.
    - Every card ID appears exactly once across the hands, the undealt cards,
      the turned-up card, the current trick and the trick history.
    - to_act is None in the FINISHED phase, and a seat otherwise.
    - Every bid made is legal for the round.
    - The tricks won add up to the number of tricks in the trick history.
    - In CHOOSE_TRUMP: a Wizard is turned up, trump is None, no seat has bid,
      and the dealer is to act.
    - In BID and PLAY: trump is trump_suit(turned_up), or any suit if a
      Wizard is turned up.
    - In BID: the seats that have bid are exactly the first ones in
      bidding_order, and to_act is the next seat in that order.
    - In CHOOSE_TRUMP and BID: no trick has been played, current_trick is
      None and every hand holds round_number cards.
    - In PLAY: every seat has bid and current_trick is not None.

    Args:
        state: The state to check. It is not changed.

    Raises:
        ValueError: If any invariant does not hold, with a message saying
            which one.
    """
    raise NotImplementedError
