"""Module for the array form of game states, which the fast engine works on.

A StateArrays holds a batch of games in fixed-size numpy arrays that Numba
can compile code for. It carries the same information as one GameState per
game, and from_game_states and to_game_state convert between the two. The
rules are not here: this module only fixes the layout.

The first axis of every array is the game. Every game has room for
MAX_PLAYERS seats, so games with different player counts fit in one batch.
Cards, seats, suits and phases are the same numbers as in the reference
engine (Suit.value and Phase.value for the last two), and NONE (-1) stands
for None and fills the entries that are not in use. In tricks_won, scores
and round_scores the unused entries are 0 instead.

Three things are stored differently from a GameState:

- A hand is a bitmask: bit c of hands[game, seat] is set if the seat holds
  card c. The 60 cards leave the sign bit clear, so the masks are int64
  rather than uint64, which Numba turns into floats when it meets an int64.
- deck is the round's whole deck in dealing order, and never changes during
  the round. It gives the turned-up card, the undealt cards and the order of
  the cards within each hand.
- played lists the round's cards in the order they were played, over all its
  tricks. With n players, trick t is played[game, n * t : n * (t + 1)], led by
  leaders[game, t]. The last one may still be in progress.

The dealer is not stored, as it follows from the player count and the round.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from alphaansage.game.cards import NUM_CARDS, Suit
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, dealer, first_player
from alphaansage.game.state import GameState, Phase, Trick, validate_state

NONE: int = -1
"""Stands for None, and fills entries that are not in use."""

MAX_ROUNDS: int = NUM_CARDS // MIN_PLAYERS
"""The most rounds in a game, and so also the most tricks in a round."""


class StateArrays(NamedTuple):
    """A batch of games, one per index of every array's first axis.

    The arrays can be changed in place. The shapes below leave out the first
    axis.
    """

    seed: NDArray[np.int64]
    """(): the game seed."""

    num_players: NDArray[np.int8]
    """(): the number of players."""

    round_number: NDArray[np.int8]
    """(): the current round, from 1."""

    phase: NDArray[np.int8]
    """(): the Phase value."""

    trump: NDArray[np.int8]
    """(): the trump Suit value, or NONE."""

    to_act: NDArray[np.int8]
    """(): the seat that acts next, or NONE once the game is finished."""

    num_played: NDArray[np.int8]
    """(): the number of cards played this round."""

    deck: NDArray[np.int8]
    """(NUM_CARDS,): the round's deck, in dealing order."""

    hands: NDArray[np.int64]
    """(MAX_PLAYERS,): the cards each seat holds, as a bitmask."""

    played: NDArray[np.int8]
    """(NUM_CARDS,): the cards played this round, in order, then NONE."""

    leaders: NDArray[np.int8]
    """(MAX_ROUNDS,): the seat that led each trick started, then NONE."""

    bids: NDArray[np.int8]
    """(MAX_PLAYERS,): each seat's bid, or NONE if it has not bid."""

    tricks_won: NDArray[np.int8]
    """(MAX_PLAYERS,): the tricks each seat has won this round."""

    scores: NDArray[np.int16]
    """(MAX_PLAYERS,): each seat's total score."""

    round_scores: NDArray[np.int16]
    """(MAX_ROUNDS, MAX_PLAYERS): each scored round's points."""


def empty_arrays(num_games: int) -> StateArrays:
    """Return arrays for a batch of games, with every entry unused.

    The games are not valid states until they are filled in.

    Args:
        num_games: The number of games, 0 or more.

    Returns:
        New arrays, holding 0 or NONE as the module docstring describes.
    """
    return StateArrays(
        seed=np.zeros(num_games, np.int64),
        num_players=np.zeros(num_games, np.int8),
        round_number=np.zeros(num_games, np.int8),
        phase=np.full(num_games, NONE, np.int8),
        trump=np.full(num_games, NONE, np.int8),
        to_act=np.full(num_games, NONE, np.int8),
        num_played=np.zeros(num_games, np.int8),
        deck=np.full((num_games, NUM_CARDS), NONE, np.int8),
        hands=np.zeros((num_games, MAX_PLAYERS), np.int64),
        played=np.full((num_games, NUM_CARDS), NONE, np.int8),
        leaders=np.full((num_games, MAX_ROUNDS), NONE, np.int8),
        bids=np.full((num_games, MAX_PLAYERS), NONE, np.int8),
        tricks_won=np.zeros((num_games, MAX_PLAYERS), np.int8),
        scores=np.zeros((num_games, MAX_PLAYERS), np.int16),
        round_scores=np.zeros((num_games, MAX_ROUNDS, MAX_PLAYERS), np.int16),
    )


def from_game_states(states: Sequence[GameState]) -> StateArrays:
    """Return the array form of a batch of states.

    to_game_state gives back equal states. The states need not come from
    their seed's deals, so hand-built and sampled states work too.

    A GameState does not record where in its hand a played card was dealt.
    The deck built here puts each seat's played cards after the ones it still
    holds, so once cards have been played, deck can differ from the deck that
    was dealt. Compare states in their GameState form, not as arrays.

    Args:
        states: The states, one per game. They may differ in player count.
            They are not changed.

    Returns:
        New arrays, with states[i] as game i.

    Raises:
        ValueError: If a state does not pass validate_state, its seed does
            not fit in 64 signed bits, or its tricks or deal could not come
            from a real round: a trick of the wrong length, a seat without
            one card per trick of the round, or no turned-up card before the
            final round.
    """
    arrays = empty_arrays(len(states))
    for game, state in enumerate(states):
        _store(arrays, game, state)
    return arrays


def to_game_state(arrays: StateArrays, game: int) -> GameState:
    """Return one game of a batch as a GameState.

    Args:
        arrays: The batch. It is not changed.
        game: The index of the game, which must hold a valid state.

    Returns:
        The state, made of plain Python values.
    """
    n = int(arrays.num_players[game])
    r = int(arrays.round_number[game])
    phase = Phase(int(arrays.phase[game]))
    trump = int(arrays.trump[game])
    to_act = int(arrays.to_act[game])
    deck: list[int] = arrays.deck[game].tolist()
    played: list[int] = arrays.played[game, : arrays.num_played[game]].tolist()
    leaders: list[int] = arrays.leaders[game].tolist()
    masks: list[int] = arrays.hands[game].tolist()
    bids: list[int] = arrays.bids[game, :n].tolist()
    scored = r if phase == Phase.FINISHED else r - 1

    tricks_done = len(played) // n
    current_trick = None
    if phase == Phase.PLAY:
        current_trick = Trick(leaders[tricks_done], tuple(played[n * tricks_done :]))

    return GameState(
        seed=int(arrays.seed[game]),
        num_players=n,
        round_number=r,
        dealer=dealer(n, r),
        phase=phase,
        hands=tuple(
            tuple(card for card in deck[_deal_slice(n, r, seat)] if masks[seat] >> card & 1)
            for seat in range(n)
        ),
        undealt=tuple(deck[n * r + 1 :]),
        turned_up=deck[n * r] if n * r < NUM_CARDS else None,
        trump=None if trump == NONE else Suit(trump),
        bids=tuple(None if bid == NONE else bid for bid in bids),
        current_trick=current_trick,
        trick_history=tuple(
            Trick(leaders[t], tuple(played[n * t : n * (t + 1)])) for t in range(tricks_done)
        ),
        tricks_won=tuple(arrays.tricks_won[game, :n].tolist()),
        scores=tuple(arrays.scores[game, :n].tolist()),
        round_scores=tuple(tuple(row) for row in arrays.round_scores[game, :scored, :n].tolist()),
        to_act=None if to_act == NONE else to_act,
    )


def _deal_slice(num_players: int, round_number: int, seat: int) -> slice:
    """Return where in the deck a seat's cards are, in the order it was dealt them."""
    first = (seat - first_player(num_players, round_number)) % num_players
    return slice(first, num_players * round_number, num_players)


def _store(arrays: StateArrays, game: int, state: GameState) -> None:
    """Write a state into an unused game of a batch; see from_game_states."""
    validate_state(state)
    n, r = state.num_players, state.round_number
    if not -(2**63) <= state.seed < 2**63:
        raise ValueError(f"The seed must fit in 64 signed bits: {state.seed}")
    if state.turned_up is None and n * r < NUM_CARDS:
        raise ValueError("A card is turned up in every round but the final one.")

    # The cards each seat was dealt: the ones it holds, then the ones it played.
    dealt = [list(hand) for hand in state.hands]
    tricks = list(state.trick_history)
    if any(len(trick.cards) != n for trick in tricks):
        raise ValueError(f"Every completed trick must hold {n} cards.")
    if state.current_trick is not None:
        if len(state.current_trick.cards) >= n:
            raise ValueError(f"The trick in progress must hold fewer than {n} cards.")
        tricks.append(state.current_trick)
    for trick in tricks:
        for i, card in enumerate(trick.cards):
            dealt[(trick.leader + i) % n].append(card)
    if any(len(cards) != r for cards in dealt):
        raise ValueError(f"Every seat must have been dealt {r} cards.")

    arrays.seed[game] = state.seed
    arrays.num_players[game] = n
    arrays.round_number[game] = r
    arrays.phase[game] = state.phase.value
    arrays.trump[game] = NONE if state.trump is None else state.trump.value
    arrays.to_act[game] = NONE if state.to_act is None else state.to_act

    for seat, cards in enumerate(dealt):
        arrays.deck[game, _deal_slice(n, r, seat)] = cards
        arrays.hands[game, seat] = sum(1 << card for card in state.hands[seat])
    if state.turned_up is not None:
        arrays.deck[game, n * r] = state.turned_up
        arrays.deck[game, n * r + 1 :] = state.undealt

    played = [card for trick in tricks for card in trick.cards]
    arrays.num_played[game] = len(played)
    arrays.played[game, : len(played)] = played
    arrays.leaders[game, : len(tricks)] = [trick.leader for trick in tricks]

    arrays.bids[game, :n] = [NONE if bid is None else bid for bid in state.bids]
    arrays.tricks_won[game, :n] = state.tricks_won
    arrays.scores[game, :n] = state.scores
    if state.round_scores:
        arrays.round_scores[game, : len(state.round_scores), :n] = state.round_scores
