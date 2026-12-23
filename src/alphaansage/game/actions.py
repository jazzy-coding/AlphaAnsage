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
to act may take, and apply returns the state after one is taken. apply never
changes the state it is given, and every state it returns passes
validate_state. The rules themselves live in bidding, dealing and tricks;
these functions only apply them to a GameState. A round starts like this:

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
                  opens an empty trick that the winner leads
    ============  ==============================================

After the round's last trick every hand is empty and no action is legal:
scoring the round and dealing the next one are not handled yet.
"""

import dataclasses
from dataclasses import dataclass

from alphaansage.game.bidding import bidding_order, legal_bids, next_bidder
from alphaansage.game.cards import NUM_CARDS, Suit
from alphaansage.game.rounds import MIN_PLAYERS, first_player
from alphaansage.game.state import GameState, Phase, Trick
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
        case ChooseTrump(suit):
            return TRUMP_OFFSET + suit.value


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
      removes the duplicates. Once every trick of the round has been played
      the hands are empty and there are no actions.
    - FINISHED: no actions.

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
        case Phase.FINISHED:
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
      by the winner, who acts. After the round's last trick this leaves
      every hand empty, so legal_actions gives no actions.

    Nothing else changes: the fields an action does not name above (such
    as the turned-up card, the undealt cards and the scores) are carried
    over.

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
        case PlayCard(card):
            return _play_card(state, card)


def _legal_card_plays(state: GameState) -> tuple[PlayCard, ...]:
    """Return the PlayCard actions legal in a PLAY state; see legal_actions."""
    # Someone always acts, and a trick is always in progress, in the PLAY phase.
    assert state.to_act is not None
    assert state.current_trick is not None
    hand = state.hands[state.to_act]
    if not hand:
        # Every trick of the round has been played.
        return ()
    cards = legal_plays(hand, state.current_trick.cards)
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
    return dataclasses.replace(
        state,
        hands=tuple(hands),
        current_trick=Trick(leader=winner, cards=()),
        trick_history=(*state.trick_history, trick),
        tricks_won=tuple(tricks_won),
        to_act=winner,
    )
