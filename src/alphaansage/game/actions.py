"""Module for the action encoding shared by the engine, masks and policy heads.

Every decision a player makes has one fixed integer ID, from 0 to
NUM_ACTIONS - 1:

    ======  =====================  ==============================
    IDs     Action                 Encoding
    ======  =====================  ==============================
    0-59    play a card            CARD_OFFSET + card ID
    60-80   bid 0 to MAX_BID       BID_OFFSET + tricks
    81-84   choose the trump suit  TRUMP_OFFSET + Suit.value
    ======  =====================  ==============================

Cards come first so a card action's ID is the card's ID. The bid range is
sized for the largest hand (the final round with 3 players); in smaller hands
the action mask rules out the bids that are too high.

The 4 Wizards and the 4 Jesters each keep their own action ID, though which
copy is played makes no difference. The action mask, not this encoding,
removes the duplicates by allowing only the lowest-ID copy in the hand.

This module also holds the step API: legal_actions gives the actions the seat
to act may take, apply returns the state after one is taken, is_terminal says
whether the game is over and returns gives the final scores. apply never
changes the state it is given, and every state it returns passes
validate_state. The rules themselves live in bidding, dealing, tricks and
scoring; these functions only apply them to a GameState. A round goes like
this:

    ============  ==============================================
    Phase         Transition
    ============  ==============================================
    CHOOSE_TRUMP  the dealer's ChooseTrump sets trump; go to BID
    BID           each PlaceBid records the seat's bid; after the
                  last one, go to PLAY with an empty first trick
                  led by the seat left of the dealer
    PLAY          each PlayCard moves the card from the seat's
                  hand to the current trick, and the seat to the
                  left acts; the trick's last card credits the
                  winner, moves the trick to trick_history and
                  opens an empty trick that the winner leads; the
                  round's last trick also ends the round
    ============  ==============================================

Ending a round scores it, and the same apply call then deals the next round
from the game seed and the round number, with the dealer one seat to the
left. Ending the final round finishes the game instead. Because each deal
depends on nothing but (seed, round number), how earlier rounds were played
never changes a later deal, which is what makes duplicate-deal matches
possible.
"""

import dataclasses
from dataclasses import dataclass
from typing import Literal, assert_type

from alphaansage.game.bidding import bidding_order, legal_bids, next_bidder
from alphaansage.game.cards import NUM_CARDS, Suit
from alphaansage.game.rounds import MIN_PLAYERS, first_player, num_rounds
from alphaansage.game.scoring import round_score
from alphaansage.game.state import GameState, Phase, Trick, start_round
from alphaansage.game.tricks import legal_plays, trick_winner

MAX_BID: int = NUM_CARDS // MIN_PLAYERS
NUM_BIDS: int = MAX_BID + 1
NUM_TRUMP_CHOICES: int = len(Suit)

CARD_OFFSET: int = 0
BID_OFFSET: int = CARD_OFFSET + NUM_CARDS
TRUMP_OFFSET: int = BID_OFFSET + NUM_BIDS
NUM_ACTIONS: int = TRUMP_OFFSET + NUM_TRUMP_CHOICES


@dataclass(frozen=True)
class PlayCard:
    """Play a card from the hand."""

    card: int
    """The card ID, from 0 to NUM_CARDS - 1."""


@dataclass(frozen=True)
class PlaceBid:
    """Bid a number of tricks."""

    tricks: int
    """The number of tricks bid, from 0 to MAX_BID."""


@dataclass(frozen=True)
class ChooseTrump:
    """Choose the trump suit, as the dealer does when a Wizard is turned up."""

    suit: Suit
    """The suit chosen as trump."""


type Action = PlayCard | PlaceBid | ChooseTrump
"""Any decision a player can make."""


def encode_action(action: Action) -> int:
    """Return the integer ID of an action.

    decode_action(encode_action(action)) gives back an equal action.

    Args:
        action: The action to encode.

    Returns:
        The action ID, from 0 to NUM_ACTIONS - 1.

    Raises:
        ValueError: If a PlayCard's card is outside 0 to NUM_CARDS - 1, or a
            PlaceBid's tricks is outside 0 to MAX_BID.
    """
    match action:
        case PlayCard(card):
            if not 0 <= card < NUM_CARDS:
                raise ValueError(f"Invalid card ID: {card}")
            return CARD_OFFSET + card
        case PlaceBid(tricks):
            if not 0 <= tricks <= MAX_BID:
                raise ValueError(f"Invalid bid: {tricks}")
            return BID_OFFSET + tricks
        case _:
            # Only ChooseTrump is left. A wildcard, rather than a last case
            # that names it, leaves coverage no impossible fall-through
            # branch; assert_type has mypy prove nothing else can reach it.
            assert_type(action, ChooseTrump)
            return TRUMP_OFFSET + action.suit.value


def decode_action(action_id: int) -> Action:
    """Return the action with the given integer ID.

    encode_action(decode_action(action_id)) gives back the same ID.

    Args:
        action_id: The action ID, from 0 to NUM_ACTIONS - 1.

    Returns:
        The action.

    Raises:
        ValueError: If the action ID is outside 0 to NUM_ACTIONS - 1.
    """
    if not 0 <= action_id < NUM_ACTIONS:
        raise ValueError(f"Invalid action ID: {action_id}")
    if action_id < BID_OFFSET:
        return PlayCard(action_id - CARD_OFFSET)
    if action_id < TRUMP_OFFSET:
        return PlaceBid(action_id - BID_OFFSET)
    return ChooseTrump(Suit(action_id - TRUMP_OFFSET))


def legal_actions(state: GameState) -> tuple[Action, ...]:
    """Return the actions the seat to act may take.

    - CHOOSE_TRUMP: a ChooseTrump for every suit.
    - BID: a PlaceBid for every bid from 0 to the round number.
    - PLAY: a PlayCard for every card the seat to act may play to the
      current trick, as tricks.legal_plays decides. Every copy of a Wizard
      or Jester in the hand is listed; the action mask, not this function,
      removes the duplicates.
    - FINISHED: no actions. This is the only phase with none.

    Args:
        state: The current state. It is not changed.

    Returns:
        The legal actions, in ascending order of action ID.
    """
    match state.phase:
        case Phase.CHOOSE_TRUMP:
            return tuple(ChooseTrump(suit) for suit in Suit)
        case Phase.BID:
            return tuple(PlaceBid(bid) for bid in legal_bids(state.num_players, state.round_number))
        case Phase.PLAY:
            return _legal_card_plays(state)
        case _:  # Only FINISHED is left; see encode_action for why a wildcard.
            assert_type(state.phase, Literal[Phase.FINISHED])
            return ()


def apply(state: GameState, action: Action) -> GameState:
    """Return the state after the seat to act takes an action.

    - ChooseTrump in CHOOSE_TRUMP: trump becomes the chosen suit, and the
      round moves to BID with the seat left of the dealer to act.
    - PlaceBid in BID: the bid is recorded for the seat to act, and the next
      seat in bidding order acts. Once every seat has bid, the round moves to
      PLAY: current_trick is an empty trick led by the seat left of the
      dealer, and that seat acts.
    - PlayCard in PLAY: the card leaves the hand of the seat to act (the
      rest of the hand keeps its order) and is added to the end of the
      current trick. If the trick is not yet complete, the seat to the left
      acts. If that was the trick's last card, tricks.trick_winner decides
      the winner, the trick moves to the end of trick_history, the winner's
      tricks_won goes up by 1, and current_trick becomes an empty trick led
      by the winner, who acts.
    - PlayCard that completes the round's last trick ends the round. The
      trick is credited as above, then each seat scores
      scoring.round_score(bid, tricks won) and that row of points is
      appended to round_scores. Before the final round, the result is the
      start of the next round, exactly
      state.start_round(num_players, seed, round_number + 1, round_scores)
      with the new row included: the dealer moves one seat to the left,
      and the deal depends only on the seed and the new round number.
      After the final round, the result is the FINISHED state instead:
      round_scores and scores include the new row, current_trick and to_act
      are None, and the round's bids, tricks, trick_history, hands (now
      empty) and cards are kept as they were after the last trick.

    Nothing else changes: the fields an action does not name above (such
    as the turned-up card, the undealt cards and the scores, until a round
    ends) are carried over.

    Args:
        state: The current state. It is not changed.
        action: The action to take. It must be in legal_actions(state).

    Returns:
        The new state.

    Raises:
        ValueError: If the action is not legal in the state, for example a
            bid during trump choice, a bid above the round number, a card
            not in the hand of the seat to act, a card that fails to follow
            suit, or any action once the game is finished. The message
            names the action and the phase.
    """
    if action not in legal_actions(state):
        raise ValueError(f"{action!r} is not legal in the {state.phase.name} phase.")

    n, r = state.num_players, state.round_number
    match action:
        case ChooseTrump(suit):
            return dataclasses.replace(
                state, phase=Phase.BID, trump=suit, to_act=first_player(n, r)
            )
        case PlaceBid(tricks):
            assert state.to_act is not None  # Someone always acts in the BID phase.
            bids = list(state.bids)
            bids[state.to_act] = tricks
            made = [bid for seat in bidding_order(n, r) if (bid := bids[seat]) is not None]
            bidder = next_bidder(n, r, made)
            if bidder is not None:
                return dataclasses.replace(state, bids=tuple(bids), to_act=bidder)
            lead = first_player(n, r)
            return dataclasses.replace(
                state,
                phase=Phase.PLAY,
                bids=tuple(bids),
                current_trick=Trick(leader=lead, cards=()),
                to_act=lead,
            )
        case _:  # Only PlayCard is left; see encode_action for why a wildcard.
            assert_type(action, PlayCard)
            return _play_card(state, action.card)


def is_terminal(state: GameState) -> bool:
    """Return True if the game is over.

    The game is over only once the final round has been scored, which puts
    it in the FINISHED phase. A round that has just ended is never terminal
    before the final round: apply deals the next round straight away.

    Args:
        state: The current state. It is not changed.

    Returns:
        True in the FINISHED phase, otherwise False.
    """
    return state.phase == Phase.FINISHED


def returns(state: GameState) -> tuple[int, ...]:
    """Return each seat's final score.

    This is the sum of the seat's points over every round, the same as
    state.scores once the game is over. For the points of each round, which
    serve as the per-round reward, see state.round_scores.

    Args:
        state: A finished game. It is not changed.

    Returns:
        Each seat's final score, indexed by seat.

    Raises:
        ValueError: If the game is not over yet, that is, if
            is_terminal(state) is False. The message says the game is not
            finished.
    """
    if not is_terminal(state):
        raise ValueError(f"The game is not finished: it is in the {state.phase.name} phase.")
    return state.scores


def _legal_card_plays(state: GameState) -> tuple[PlayCard, ...]:
    """Return the PlayCard actions legal in a PLAY state; see legal_actions."""
    # Someone always acts, and a trick is always in progress, in the PLAY phase.
    assert state.to_act is not None
    assert state.current_trick is not None
    # The round's last trick ends it, so the seat to act always holds a card.
    cards = legal_plays(state.hands[state.to_act], state.current_trick.cards)
    return tuple(PlayCard(card) for card in sorted(cards))


def _play_card(state: GameState, card: int) -> GameState:
    """Return the state after the seat to act plays a legal card; see apply."""
    assert state.to_act is not None
    assert state.current_trick is not None
    n, seat = state.num_players, state.to_act

    hands = list(state.hands)
    hands[seat] = tuple(held for held in hands[seat] if held != card)
    trick = Trick(leader=state.current_trick.leader, cards=(*state.current_trick.cards, card))

    if len(trick.cards) < n:
        return dataclasses.replace(
            state, hands=tuple(hands), current_trick=trick, to_act=(seat + 1) % n
        )

    winner = trick_winner(trick.cards, trick.leader, state.trump)
    tricks_won = list(state.tricks_won)
    tricks_won[winner] += 1
    trick_history = (*state.trick_history, trick)

    if len(trick_history) < state.round_number:
        return dataclasses.replace(
            state,
            hands=tuple(hands),
            current_trick=Trick(leader=winner, cards=()),
            trick_history=trick_history,
            tricks_won=tuple(tricks_won),
            to_act=winner,
        )

    # That was the round's last trick: score the round.
    points = tuple(
        round_score(bid, won) for bid, won in zip(_made_bids(state), tricks_won, strict=True)
    )
    round_scores = (*state.round_scores, points)
    if state.round_number < num_rounds(n):
        return start_round(n, state.seed, state.round_number + 1, round_scores)

    return dataclasses.replace(
        state,
        phase=Phase.FINISHED,
        hands=tuple(hands),
        current_trick=None,
        trick_history=trick_history,
        tricks_won=tuple(tricks_won),
        scores=tuple(total + gained for total, gained in zip(state.scores, points, strict=True)),
        round_scores=round_scores,
        to_act=None,
    )


def _made_bids(state: GameState) -> tuple[int, ...]:
    """Return every seat's bid in a PLAY state, where every seat has bid."""
    bids = tuple(bid for bid in state.bids if bid is not None)
    assert len(bids) == state.num_players  # Every seat bids before play starts.
    return bids
