"""Module for the fast engine: the rules and the step function, compiled by Numba.

The functions work on one game of a StateArrays batch and change it in place.
They follow the same rules as the reference engine: from equal states, step
gives the state that actions.apply gives. Actions are the integer IDs of
alphaansage.game.actions, suits are Suit values, and NONE stands for no suit.

Each function is compiled the first time a process calls it, which takes
seconds. The compiled code is not cached on disk, because Numba would not
notice a change in a module this one takes constants from.

Setting the environment variable NUMBA_DISABLE_JIT=1 runs everything as plain
Python, which is slow but can be debugged and measured for coverage. NumPy
and Numba disagree about small integers there (NumPy keeps 1 << int8 in 8
bits), so array entries go through int() before any arithmetic.
"""

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
from numba import njit
from numpy.typing import NDArray

from alphaansage.game.actions import BID_OFFSET, CARD_OFFSET, NUM_ACTIONS, TRUMP_OFFSET
from alphaansage.game.arrays import NONE, StateArrays, empty_arrays
from alphaansage.game.cards import NUM_CARDS, NUM_RANKS, Suit
from alphaansage.game.rounds import num_rounds
from alphaansage.game.state import Phase

# Numba compiles these in as constants.
_CHOOSE_TRUMP: int = Phase.CHOOSE_TRUMP.value
_BID: int = Phase.BID.value
_PLAY: int = Phase.PLAY.value
_FINISHED: int = Phase.FINISHED.value
_NUM_SUITS: int = len(Suit)

# Each suit's block of card IDs: a Jester, the ranks, then a Wizard.
_BLOCK: int = NUM_RANKS + 2
_WIZARD: int = _BLOCK - 1

_RED_CARDS: int = sum(1 << rank for rank in range(1, NUM_RANKS + 1))
"""The suited cards of suit 0, as a bitmask. Shift by _BLOCK for the next suit."""

_SPECIAL_CARDS: int = sum((1 | 1 << _WIZARD) << (_BLOCK * suit) for suit in range(_NUM_SUITS))
"""The Wizards and Jesters, as a bitmask."""

_MOVE_SALT: int = 0x57495A4152442121
"""Keeps the random moves of a playout seed apart from the deals of the same game seed."""


def _compiled[F: Callable[..., Any]](function: F) -> F:
    """Compile a function with Numba, keeping its type, which Numba's own stubs lose."""
    return cast(F, njit(function))


# --------------------------------------------------------------- rules
@_compiled
def led_suit(trick: NDArray[np.int8]) -> int:
    """Return the suit players must follow, or NONE; see tricks.led_suit.

    Args:
        trick: The cards played so far this trick, in order.
    """
    for i in range(len(trick)):
        card = int(trick[i])
        offset = card % _BLOCK
        if offset == _WIZARD:
            return NONE
        if offset != 0:
            return card // _BLOCK
    return NONE


@_compiled
def legal_plays(hand: int, led: int) -> int:
    """Return the cards that may be played, as a bitmask; see tricks.legal_plays.

    Args:
        hand: The cards held, as a bitmask.
        led: The led suit, or NONE.
    """
    if led == NONE:
        return hand
    following = hand & (_RED_CARDS << (_BLOCK * led))
    if following == 0:
        return hand
    return following | (hand & _SPECIAL_CARDS)


@_compiled
def trick_winner(trick: NDArray[np.int8], leader: int, trump: int) -> int:
    """Return the seat that wins a completed trick; see tricks.trick_winner.

    Args:
        trick: The cards of the trick, in order, one per player.
        leader: The seat that led it.
        trump: The trump suit, or NONE.
    """
    led = led_suit(trick)
    best, best_strength = 0, 0  # A trick of only Jesters goes to the first.
    for i in range(len(trick)):
        card = int(trick[i])
        suit, offset = card // _BLOCK, card % _BLOCK
        if offset == _WIZARD:
            best = i
            break
        strength = 0
        if offset != 0:
            if suit == trump:
                strength = _BLOCK + offset
            elif suit == led:
                strength = offset
        if strength > best_strength:
            best, best_strength = i, strength
    return (leader + best) % len(trick)


@_compiled
def round_score(bid: int, tricks_taken: int) -> int:
    """Return a seat's points for a round; see scoring.round_score."""
    if bid == tricks_taken:
        return 20 + 10 * tricks_taken
    return -10 * abs(bid - tricks_taken)


# --------------------------------------------------------------- dealing
@_compiled
def _mix64(value: Any) -> Any:
    """Return cards.mix64 of a uint64, as a uint64."""
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


@_compiled
def _shuffle(deck: NDArray[np.int8], key: Any) -> None:
    """Fill deck with cards.shuffled_deck(key), for a uint64 key."""
    for card in range(NUM_CARDS):
        deck[card] = card
    for i in range(NUM_CARDS - 1, 0, -1):
        key += np.uint64(0x9E3779B97F4A7C15)
        j = np.int64(_mix64(key) % np.uint64(i + 1))
        deck[i], deck[j] = deck[j], deck[i]


@_compiled
def _start_round(arrays: StateArrays, game: int, round_number: int) -> None:
    """Deal a round, as state.start_round does. The scores are left alone."""
    n = int(arrays.num_players[game])
    deck = arrays.deck[game]
    _shuffle(deck, _mix64(_mix64(np.uint64(arrays.seed[game])) + np.uint64(round_number)))

    # The dealer is seat (round_number - 1) % n, and the next seat starts.
    first = round_number % n
    arrays.round_number[game] = round_number
    arrays.num_played[game] = 0
    arrays.played[game, :] = NONE
    arrays.leaders[game, :] = NONE
    arrays.bids[game, :] = NONE
    arrays.tricks_won[game, :] = 0
    arrays.hands[game, :] = 0
    dealt = n * round_number
    for i in range(dealt):
        arrays.hands[game, (first + i) % n] |= 1 << int(deck[i])

    arrays.phase[game] = _BID
    arrays.trump[game] = NONE
    arrays.to_act[game] = first
    if dealt < NUM_CARDS:
        turned_up = int(deck[dealt])
        offset = turned_up % _BLOCK
        if offset == _WIZARD:
            arrays.phase[game] = _CHOOSE_TRUMP
            arrays.to_act[game] = (round_number - 1) % n
        elif offset != 0:
            arrays.trump[game] = turned_up // _BLOCK


@_compiled
def _start_games(arrays: StateArrays) -> None:
    """Deal round 1 of every game."""
    for game in range(len(arrays.seed)):
        _start_round(arrays, game, 1)


def new_games(num_players: int, seeds: Sequence[int]) -> StateArrays:
    """Return a batch of new games, with round 1 dealt.

    Game i equals state.new_game(num_players, seeds[i]).

    Args:
        num_players: The number of players in every game, from MIN_PLAYERS to
            MAX_PLAYERS.
        seeds: The game seeds, one per game.

    Returns:
        New arrays.

    Raises:
        ValueError: If the player count is outside MIN_PLAYERS to
            MAX_PLAYERS, or a seed does not fit in 64 signed bits.
    """
    num_rounds(num_players)  # Checks the player count.
    arrays = empty_arrays(len(seeds))
    for game, seed in enumerate(seeds):
        if not -(2**63) <= seed < 2**63:
            raise ValueError(f"The seed must fit in 64 signed bits: {seed}")
        arrays.seed[game] = seed
    arrays.num_players[:] = num_players
    _start_games(arrays)
    return arrays


# --------------------------------------------------------------- steps
@_compiled
def _playable(arrays: StateArrays, game: int) -> int:
    """Return the cards the seat to act may play, as a bitmask, in the PLAY phase."""
    played = int(arrays.num_played[game])
    trick_start = played - played % int(arrays.num_players[game])
    led = led_suit(arrays.played[game, trick_start:played])
    return legal_plays(int(arrays.hands[game, int(arrays.to_act[game])]), led)


@_compiled
def _is_legal(arrays: StateArrays, game: int, action: int) -> bool:
    """Return True if the seat to act may take the action, which can be any integer."""
    phase = int(arrays.phase[game])
    if phase == _CHOOSE_TRUMP:
        return TRUMP_OFFSET <= action < TRUMP_OFFSET + _NUM_SUITS
    if phase == _BID:
        return BID_OFFSET <= action <= BID_OFFSET + int(arrays.round_number[game])
    if phase == _PLAY:
        card = action - CARD_OFFSET
        return 0 <= card < NUM_CARDS and (_playable(arrays, game) >> card) & 1 == 1
    return False


@_compiled
def _end_round(arrays: StateArrays, game: int) -> None:
    """Score the round, then deal the next one or finish the game."""
    n, r = int(arrays.num_players[game]), int(arrays.round_number[game])
    for seat in range(n):
        points = round_score(int(arrays.bids[game, seat]), int(arrays.tricks_won[game, seat]))
        arrays.round_scores[game, r - 1, seat] = points
        arrays.scores[game, seat] += points
    if r < NUM_CARDS // n:
        _start_round(arrays, game, r + 1)
    else:
        arrays.phase[game] = _FINISHED
        arrays.to_act[game] = NONE


@_compiled
def _play_card(arrays: StateArrays, game: int, card: int) -> None:
    """Play a legal card for the seat to act."""
    n, seat = int(arrays.num_players[game]), int(arrays.to_act[game])
    played = int(arrays.num_played[game])
    arrays.hands[game, seat] ^= 1 << card
    arrays.played[game, played] = card
    played += 1
    arrays.num_played[game] = played
    if played % n != 0:
        arrays.to_act[game] = (seat + 1) % n
        return

    # The card completed a trick. The seat to the left of the last one led it.
    leader = (seat + 1) % n
    trick = arrays.played[game, played - n : played]
    winner = trick_winner(trick, leader, int(arrays.trump[game]))
    arrays.tricks_won[game, winner] += 1
    if played < n * int(arrays.round_number[game]):
        arrays.leaders[game, played // n] = winner
        arrays.to_act[game] = winner
    else:
        _end_round(arrays, game)


@_compiled
def _apply(arrays: StateArrays, game: int, action: int) -> None:
    """Take an action without checking that it is legal; see step."""
    n = int(arrays.num_players[game])
    first = int(arrays.round_number[game]) % n
    phase = int(arrays.phase[game])
    if phase == _CHOOSE_TRUMP:
        arrays.trump[game] = action - TRUMP_OFFSET
        arrays.phase[game] = _BID
        arrays.to_act[game] = first
    elif phase == _BID:
        seat = int(arrays.to_act[game])
        arrays.bids[game, seat] = action - BID_OFFSET
        following = (seat + 1) % n
        arrays.to_act[game] = following
        if following == first:  # Everyone has bid.
            arrays.phase[game] = _PLAY
            arrays.leaders[game, 0] = first
    else:
        _play_card(arrays, game, action - CARD_OFFSET)


@_compiled
def _check_game(arrays: StateArrays, game: int) -> None:
    """Raise IndexError for a game outside the batch, as compiled indexing would not."""
    if not 0 <= game < len(arrays.seed):
        raise IndexError("The batch has no game with that index.")


@_compiled
def step(arrays: StateArrays, game: int, action: int) -> None:
    """Take an action for the seat to act, changing the game in place.

    The game becomes what actions.apply returns for the same state and
    action. That includes ending a round, which scores it and deals the next
    one or finishes the game.

    Args:
        arrays: The batch. Only the given game changes.
        game: The index of the game, which must hold a valid state.
        action: The action ID.

    Raises:
        ValueError: If the action is not legal. Nothing is changed.
        IndexError: If the batch has no such game.
    """
    _check_game(arrays, game)
    if not _is_legal(arrays, game, action):
        raise ValueError("The action is not legal in the current state.")
    _apply(arrays, game, action)


@_compiled
def legal_mask(arrays: StateArrays, game: int, out: NDArray[np.bool_]) -> None:
    """Fill in which actions the seat to act may take.

    The actions are those of actions.legal_actions, so every copy of a Wizard
    or Jester in the hand is included. A finished game has none.

    Args:
        arrays: The batch. It is not changed.
        game: The index of the game, which must hold a valid state.
        out: An array of NUM_ACTIONS entries. Entry i becomes True if action
            i is legal, otherwise False.

    Raises:
        ValueError: If out does not have NUM_ACTIONS entries.
        IndexError: If the batch has no such game.
    """
    _check_game(arrays, game)
    if len(out) != NUM_ACTIONS:
        raise ValueError("The mask must have one entry per action.")
    out[:] = False
    phase = int(arrays.phase[game])
    if phase == _CHOOSE_TRUMP:
        out[TRUMP_OFFSET : TRUMP_OFFSET + _NUM_SUITS] = True
    elif phase == _BID:
        out[BID_OFFSET : BID_OFFSET + int(arrays.round_number[game]) + 1] = True
    elif phase == _PLAY:
        playable = _playable(arrays, game)
        for card in range(NUM_CARDS):
            out[CARD_OFFSET + card] = (playable >> card) & 1 == 1


# --------------------------------------------------------------- playouts
@_compiled
def random_action(arrays: StateArrays, game: int, draw: Any) -> int:
    """Return the legal action that a random number picks.

    With k legal actions, in ascending order, this is number draw % k, so a
    uniform draw makes them equally likely. (The bias from the modulo is far
    too small to measure.)

    Args:
        arrays: The batch. It is not changed.
        game: The index of the game, which must hold a valid state that is
            not finished. This is not checked.
        draw: A random uint64.

    Returns:
        The action ID.
    """
    phase = int(arrays.phase[game])
    if phase == _CHOOSE_TRUMP:
        return TRUMP_OFFSET + int(np.int64(draw % np.uint64(_NUM_SUITS)))
    if phase == _BID:
        num_bids = int(arrays.round_number[game]) + 1
        return BID_OFFSET + int(np.int64(draw % np.uint64(num_bids)))

    playable = _playable(arrays, game)
    count, rest = 0, playable
    while rest != 0:
        rest &= rest - 1  # Clears the lowest set bit.
        count += 1
    for _ in range(int(np.int64(draw % np.uint64(count)))):
        playable &= playable - 1
    card = 0
    while (playable >> card) & 1 == 0:
        card += 1
    return CARD_OFFSET + card


@_compiled
def random_playouts(arrays: StateArrays, seed: int) -> None:
    """Play every game to the end, taking uniformly random legal actions.

    This is playout.random_playout for a batch, from any states. The deals
    are the same for the same game seeds, but the moves are not: they come
    from a SplitMix64 generator instead of random.Random. Each game has its
    own, started from the seed and the game's index, so equal games in one
    batch are played differently.

    Args:
        arrays: The batch, which must hold valid states. Every game ends up
            finished; those already finished do not change.
        seed: The seed for the moves, which must fit in 64 signed bits. The
            same arrays and seed always give the same result.
    """
    start = _mix64(np.uint64(np.int64(seed)) ^ np.uint64(_MOVE_SALT))
    for game in range(len(arrays.seed)):
        key = _mix64(start + np.uint64(game))
        while int(arrays.phase[game]) != _FINISHED:
            key += np.uint64(0x9E3779B97F4A7C15)
            _apply(arrays, game, random_action(arrays, game, _mix64(key)))
