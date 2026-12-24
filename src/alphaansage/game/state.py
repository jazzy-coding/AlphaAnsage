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

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from alphaansage.game.bidding import Bid, bidding_order, is_legal_bid
from alphaansage.game.cards import DECK, Suit, is_wizard, mix64, shuffled_deck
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
        round_scores: Each scored round's points for every seat, oldest
            first, so round_scores[i][seat] is what seat scored in round
            i + 1. The rows add up to scores. The last row is the reward for
            the round that has just ended.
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
    round_scores: tuple[tuple[int, ...], ...]
    to_act: int | None


@dataclass(frozen=True)
class InformationState:
    """What one player can see of a game: everything except hidden cards.

    Other seats' hands and the undealt cards are left out, and so is the game
    seed, because every deal is derived from it. Two game states that differ
    only in those give the same information state for a seat, so an agent
    that acts on it cannot cheat.

    Attributes:
        seat: The seat whose view this is.
        num_players: The number of players.
        round_number: The current round.
        dealer: The seat that deals the current round.
        phase: The current phase.
        hand: The cards this seat holds.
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
        round_scores: Each scored round's points for every seat, oldest
            first.
        to_act: The seat that acts next, or None once the game is FINISHED.
    """

    seat: int
    num_players: int
    round_number: int
    dealer: int
    phase: Phase
    hand: tuple[int, ...]
    turned_up: int | None
    trump: Suit | None
    bids: tuple[Bid | None, ...]
    current_trick: Trick | None
    trick_history: tuple[Trick, ...]
    tricks_won: tuple[int, ...]
    scores: tuple[int, ...]
    round_scores: tuple[tuple[int, ...], ...]
    to_act: int | None


def new_game(num_players: int, seed: int) -> GameState:
    """Return the state at the start of a new game, with round 1 dealt.

    Seat 0 deals round 1. If the turned-up card is a Wizard the game starts in
    the CHOOSE_TRUMP phase with the dealer to act. Otherwise trump is set from
    the turned-up card and the game starts in the BID phase with the seat left
    of the dealer to act. Every bid is None, no tricks have been played, every
    score is 0 and no round has been scored.

    The deal depends only on the seed, so the same seed always gives the same
    state, and only the given seed is used, never the global random state.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        seed: The game seed. Any int is allowed, but seeds that are equal
            modulo 2**64 give the same deals.

    Returns:
        The initial state.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS.
    """
    return start_round(num_players, seed, 1, ())


def start_round(
    num_players: int, seed: int, round_number: int, round_scores: Sequence[Sequence[int]]
) -> GameState:
    """Return the state at the start of a round, with the round just dealt.

    The deck is shuffled from the game seed and the round number only, the
    same way new_game deals round 1, so start_round(n, seed, 1, ()) equals
    new_game(n, seed). The scores of earlier rounds never change the deal.

    If the turned-up card is a Wizard the round starts in the CHOOSE_TRUMP
    phase with the dealer to act. Otherwise trump is set from the turned-up
    card (None for a Jester, or in the final round when nothing is turned
    up) and the round starts in the BID phase with the seat left of the
    dealer to act. Every bid is None and no tricks have been played.
    round_scores is carried over as a tuple of tuples, and scores is its
    rows added up seat by seat (all 0 in round 1).

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        seed: The game seed. Any int is allowed, but seeds that are equal
            modulo 2**64 give the same deals.
        round_number: The round, from 1 to num_rounds(num_players).
        round_scores: Each earlier round's points for every seat, oldest
            first: one row per earlier round, each with one entry per seat.
            It is not changed.

    Returns:
        The state at the start of the round.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, the round is outside 1 to num_rounds(num_players),
            round_scores does not have round_number - 1 rows, or any row does
            not have one entry per seat. The message names round_scores for
            the last two.
    """
    # Check in argument order, so the first bad argument is the one reported.
    if not 1 <= round_number <= num_rounds(num_players):  # num_rounds checks the players.
        raise ValueError(f"Invalid round for {num_players} players: {round_number}")
    if len(round_scores) != round_number - 1:
        raise ValueError(
            f"round_scores has {len(round_scores)} rows, not one per earlier round "
            f"({round_number - 1})."
        )
    if any(len(row) != num_players for row in round_scores):
        raise ValueError(f"Every row of round_scores must have one entry per seat ({num_players}).")
    history = tuple(tuple(row) for row in round_scores)
    scores = tuple(sum(row[seat] for row in history) for seat in range(num_players))

    deck = _round_deck(seed, round_number)
    dealt = deal(deck, num_players, round_number)
    turned_up = dealt.turned_up
    round_dealer = dealer(num_players, round_number)

    if dealer_chooses_trump(turned_up):
        phase, trump, to_act = Phase.CHOOSE_TRUMP, None, round_dealer
    else:
        phase = Phase.BID
        trump = trump_suit(turned_up)
        to_act = first_player(num_players, round_number)

    # deal uses num_players * round_number cards, then turns up the next one.
    used = num_players * round_number + (0 if turned_up is None else 1)

    return GameState(
        seed=seed,
        num_players=num_players,
        round_number=round_number,
        dealer=round_dealer,
        phase=phase,
        hands=dealt.hands,
        undealt=tuple(deck[used:]),
        turned_up=turned_up,
        trump=trump,
        bids=(None,) * num_players,
        current_trick=None,
        trick_history=(),
        tricks_won=(0,) * num_players,
        scores=scores,
        round_scores=history,
        to_act=to_act,
    )


def _round_deck(seed: int, round_number: int) -> list[int]:
    """Return the shuffled deck for one round of a game.

    The order depends only on the game seed and the round number, so play in
    earlier rounds cannot change a later deal. The seed is scrambled before
    the round is added, so that round 2 of one seed is not round 1 of the
    next. Only the seed's low 64 bits count.
    """
    return shuffled_deck(mix64(mix64(seed) + round_number))


def validate_state(state: GameState) -> None:
    """Check that a state is internally consistent.

    These invariants are checked:

    - The player count is from MIN_PLAYERS to MAX_PLAYERS, the round is from
      1 to num_rounds(num_players), and the dealer is
      dealer(num_players, round_number).
    - hands, bids, tricks_won and scores each have one entry per seat.
    - round_scores has one row per scored round: round_number - 1 rows, or
      round_number once the game is FINISHED. Every row has one entry per
      seat, and the rows add up, seat by seat, to scores.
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
    - In PLAY: every seat has bid, current_trick is not None, and fewer than
      round_number tricks have been played (the round's last trick moves
      the game on to the next round).
    - In FINISHED: the round is num_rounds(num_players), every seat has bid,
      current_trick is None and all round_number tricks have been played.

    Args:
        state: The state to check. It is not changed.

    Raises:
        ValueError: If any invariant does not hold, with a message saying
            which one.
    """
    n = state.num_players
    r = state.round_number

    # Players, round and dealer. These come first: everything below indexes
    # by seat or depends on the round.
    if not MIN_PLAYERS <= n <= MAX_PLAYERS:
        raise ValueError(f"Invalid player count: {n}")
    if not 1 <= r <= num_rounds(n):
        raise ValueError(f"Invalid round for {n} players: {r}")
    if state.dealer != dealer(n, r):
        raise ValueError(f"Seat {dealer(n, r)} deals round {r}, not seat {state.dealer}.")

    # One entry per seat.
    for name, per_seat in (
        ("hands", state.hands),
        ("bids", state.bids),
        ("tricks_won", state.tricks_won),
        ("scores", state.scores),
    ):
        if len(per_seat) != n:
            raise ValueError(f"{name} has {len(per_seat)} entries, not one per seat ({n}).")

    # One row of round scores per scored round, adding up to the scores.
    scored = r if state.phase == Phase.FINISHED else r - 1
    if len(state.round_scores) != scored:
        raise ValueError(
            f"round_scores has {len(state.round_scores)} rows, not one per scored round ({scored})."
        )
    if any(len(row) != n for row in state.round_scores):
        raise ValueError(f"Every row of round_scores must have one entry per seat ({n}).")
    totals = tuple(sum(row[seat] for row in state.round_scores) for seat in range(n))
    if state.scores != totals:
        raise ValueError(f"scores must be the round_scores added up, {totals}, not {state.scores}.")

    # Every card exactly once. Sorting against DECK also catches IDs out of range.
    cards = [card for hand in state.hands for card in hand]
    cards.extend(state.undealt)
    if state.turned_up is not None:
        cards.append(state.turned_up)
    if state.current_trick is not None:
        cards.extend(state.current_trick.cards)
    for trick in state.trick_history:
        cards.extend(trick.cards)
    if sorted(cards) != list(DECK):
        raise ValueError("The state must hold every card ID exactly once.")

    # Who acts.
    if state.phase == Phase.FINISHED:
        if state.to_act is not None:
            raise ValueError("No one acts once the game is finished.")
    elif state.to_act is None or not 0 <= state.to_act < n:
        raise ValueError(f"to_act must be a seat, not {state.to_act}.")

    # Bids and tricks.
    if any(bid is not None and not is_legal_bid(n, r, bid) for bid in state.bids):
        raise ValueError(f"Every bid must be from 0 to {r}.")
    if sum(state.tricks_won) != len(state.trick_history):
        raise ValueError("The tricks won must add up to the tricks played.")

    # Phase rules.
    wizard_up = state.turned_up is not None and is_wizard(state.turned_up)

    if state.phase == Phase.CHOOSE_TRUMP:
        if not wizard_up:
            raise ValueError("The dealer chooses trump only when a Wizard is turned up.")
        if state.trump is not None:
            raise ValueError("Trump cannot be set before the dealer chooses it.")
        if any(bid is not None for bid in state.bids):
            raise ValueError("No seat bids before trump is chosen.")
        if state.to_act != state.dealer:
            raise ValueError("The dealer must act to choose trump.")

    if state.phase in (Phase.BID, Phase.PLAY):
        # trump_suit raises for a Wizard with no chosen suit, so check it first.
        if wizard_up:
            if state.trump is None:
                raise ValueError("A Wizard is turned up, so the dealer must have chosen trump.")
        elif state.trump != trump_suit(state.turned_up):
            raise ValueError(f"Trump must be {trump_suit(state.turned_up)}, not {state.trump}.")

    if state.phase == Phase.BID:
        order = bidding_order(n, r)
        made = sum(bid is not None for bid in state.bids)
        if any(state.bids[seat] is None for seat in order[:made]):
            raise ValueError("Seats must bid in bidding order.")
        if made == n:
            raise ValueError("Every seat has bid, so bidding is over.")
        if state.to_act != order[made]:
            raise ValueError(f"Seat {order[made]} bids next, not seat {state.to_act}.")

    if state.phase in (Phase.CHOOSE_TRUMP, Phase.BID):
        if state.trick_history or state.current_trick is not None:
            raise ValueError("No trick is played before bidding ends.")
        if any(len(hand) != r for hand in state.hands):
            raise ValueError(f"Every hand must hold {r} cards before play starts.")

    if state.phase in (Phase.PLAY, Phase.FINISHED) and any(bid is None for bid in state.bids):
        raise ValueError("Every seat must bid before play starts.")

    if state.phase == Phase.PLAY:
        if state.current_trick is None:
            raise ValueError("A trick must be in progress during play.")
        if len(state.trick_history) >= r:
            raise ValueError(f"Every trick of round {r} has been played, so the round is over.")

    if state.phase == Phase.FINISHED:
        if r != num_rounds(n):
            raise ValueError(f"The game finishes in round {num_rounds(n)}, not round {r}.")
        if state.current_trick is not None:
            raise ValueError("No trick is in progress once the game is finished.")
        if len(state.trick_history) != r:
            raise ValueError(f"All {r} tricks of the final round must have been played.")


def information_state(state: GameState, seat: int) -> InformationState:
    """Return what one seat can see of a game.

    The seat's own hand is copied from state.hands[seat]. Every public field
    is copied unchanged; the other hands, the undealt cards and the seed are
    dropped.

    Args:
        state: The full state. It is not changed.
        seat: The seat to view the game from, from 0 to num_players - 1.

    Returns:
        The seat's information state.

    Raises:
        ValueError: If seat is not a seat in the game.
    """
    if not 0 <= seat < state.num_players:
        raise ValueError(f"Invalid seat for {state.num_players} players: {seat}")
    return InformationState(
        seat=seat,
        num_players=state.num_players,
        round_number=state.round_number,
        dealer=state.dealer,
        phase=state.phase,
        hand=state.hands[seat],
        turned_up=state.turned_up,
        trump=state.trump,
        bids=state.bids,
        current_trick=state.current_trick,
        trick_history=state.trick_history,
        tricks_won=state.tricks_won,
        scores=state.scores,
        round_scores=state.round_scores,
        to_act=state.to_act,
    )
