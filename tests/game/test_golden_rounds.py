"""Golden-round tests: whole rounds worked out by hand, played through the engine.

Each case fixes every hand, the turned-up card, the bids and every card
played, together with the results worked out by hand: who wins each trick
and what each seat scores. The test builds the start of the round, plays it
through the engine and checks it reaches the same results. These tests pin
the engine to known answers, where the property tests only check that it is
consistent with itself. Every round is played in the reference engine and in
the fast engine.

The rulebook has no worked examples to copy, so every case here was worked
out by hand. They cover the cases most easily got wrong: a Wizard led, a
Jester led, a trick of only Jesters, a Wizard turned up so the dealer chooses
trump, and the final round, where nothing is turned up and there is no trump.

How to read a case:

- Cards are written as cards.card_str writes them: R, B, G, Y and a rank from
  1 to 13 for the suits, W1 to W4 for the Wizards and J1 to J4 for the
  Jesters.
- hands, bids and points are indexed by seat. The round number is the hand
  size, and the dealer and first player follow alphaansage.game.rounds:
  seat (round - 1) % players deals and the seat to its left leads.
- tricks lists each trick's cards in the order they were played, starting
  with its leader: the first player for the first trick, then the winner of
  the trick before. A card written R9(not Y4) means R9 was played, and that
  playing Y4 instead must be rejected, for example because the player must
  follow suit. Several refused cards are separated by commas: R9(not Y4,B7).
"""

import re
from dataclasses import dataclass

import pytest

from alphaansage.game.actions import (
    Action,
    ChooseTrump,
    PlaceBid,
    PlayCard,
    apply,
    encode_action,
    is_terminal,
    returns,
)
from alphaansage.game.arrays import from_game_states, to_game_state
from alphaansage.game.bidding import Bid, bidding_order
from alphaansage.game.cards import DECK, Suit, is_wizard, parse_card
from alphaansage.game.dealing import trump_suit
from alphaansage.game.fast import step
from alphaansage.game.rounds import dealer, first_player, num_rounds
from alphaansage.game.state import GameState, Phase, Trick, validate_state
from alphaansage.game.tricks import trick_winner


@dataclass(frozen=True)
class GoldenRound:
    """One round, worked out by hand. See the module docstring for the format."""

    name: str
    """A short id for the test."""

    checks: str
    """What the case is for, and how its results were worked out."""

    hands: tuple[str, ...]
    """Each seat's hand, as space-separated cards."""

    turned_up: str | None
    """The turned-up card, or None in the final round."""

    trump: Suit | None
    """Trump during play: the dealer's choice when a Wizard is turned up."""

    bids: tuple[Bid, ...]
    """Each seat's bid."""

    tricks: tuple[str, ...]
    """Each trick's cards, in the order they were played, with any refused cards marked."""

    winners: tuple[int, ...]
    """The seat that wins each trick."""

    points: tuple[int, ...]
    """What each seat scores for the round."""

    earlier_scores: tuple[tuple[int, ...], ...] | None = None
    """Each earlier round's points, one row per round. None means 0 in every round."""

    @property
    def num_players(self) -> int:
        """The number of players: one per hand."""
        return len(self.hands)

    @property
    def round_number(self) -> int:
        """The round, which is the hand size."""
        return len(cards(self.hands[0]))


CASES = [
    GoldenRound(
        name="wizard-led",
        checks=(
            "A Wizard leads, so the trick has no led suit: the trump B1 and the second "
            "Wizard both lose to it. Round 2 for 3 players: seat 1 deals and seat 2 leads. "
            "Trick 1: W1 is the first Wizard, so seat 2 wins. Trick 2: seat 2 leads R2, "
            "seat 0 must follow with R13, which wins with no trump played. Seats 0 and 2 "
            "bid 1 and take 1 (30 each); seat 1 bids 0 and takes none (20)."
        ),
        hands=("R13 B1", "W3 J1", "W1 R2"),
        turned_up="B5",
        trump=Suit.BLUE,
        bids=(1, 0, 1),
        tricks=("W1 B1 W3", "R2 R13 J1"),
        winners=(2, 0),
        points=(30, 20, 30),
    ),
    GoldenRound(
        name="jester-led",
        checks=(
            "A Jester leads, so the next card, R5, sets red as the led suit and seat 1 must "
            "follow with R9 rather than Y4, and wins. Round 2 for 3 players, green trump: "
            "seat 2 leads. "
            "Trick 2: seat 1 leads Y4, and seat 2, out of yellow, wins with the trump G2. "
            "Seat 0 bids 0 and takes none (20); seat 1 bids 2 and takes 1 (-10); seat 2 "
            "bids 0 and takes 1 (-10)."
        ),
        hands=("R5 B7", "R9 Y4", "J1 G2"),
        turned_up="G3",
        trump=Suit.GREEN,
        bids=(0, 2, 0),
        tricks=("J1 R5 R9(not Y4)", "Y4 G2 B7"),
        winners=(1, 2),
        points=(20, -10, -10),
    ),
    GoldenRound(
        name="all-jesters",
        checks=(
            "Every card is a Jester, so the first one played wins: J2, from seat 1, which "
            "leads round 1 for 4 players. Trump is red but makes no difference, and nor "
            "does the Jesters' numbering. Every seat bids 0, so seat 1 misses by 1 (-10) "
            "and the others make it (20)."
        ),
        hands=("J4", "J2", "J1", "J3"),
        turned_up="R7",
        trump=Suit.RED,
        bids=(0, 0, 0, 0),
        tricks=("J2 J1 J3 J4",),
        winners=(1,),
        points=(20, -10, 20, 20),
    ),
    GoldenRound(
        name="wizard-turned-up",
        checks=(
            "W2 is turned up, so the dealer, seat 1, chooses yellow as trump before anyone "
            "bids. Round 2 for 3 players: seat 2 leads. Trick 1: seat 2 leads R4, seat 0 "
            "must follow with R13, and seat 1, out of red, wins with the trump Y3. Trick 2: "
            "seat 1 leads B12 and both others, out of blue, trump it: Y2 beats Y1, so seat 0 "
            "wins. Seat 0 bids 0 and takes 1 (-10); seat 1 bids 1 and takes 1 (30); seat 2 "
            "bids 1 and takes none (-10)."
        ),
        hands=("R13 Y2", "Y3 B12", "R4 Y1"),
        turned_up="W2",
        trump=Suit.YELLOW,
        bids=(0, 1, 1),
        tricks=("R4 R13(not Y2) Y3", "B12 Y1 Y2"),
        winners=(1, 0),
        points=(-10, 30, -10),
    ),
    GoldenRound(
        name="final-round",
        checks=(
            "Round 10 of 10 for 6 players deals all 60 cards, so nothing is turned up and "
            "there is no trump. Seat 3 deals and seat 4 leads. Tricks 1 to 8 are each one "
            "suit, so the highest card wins. Trick 9: seat 0 leads J1, B13 sets blue as the "
            "led suit and wins, and the other 13s, off-suit, lose. Trick 10: seat 1 leads "
            "J3, and W2 is the first Wizard, so seat 2 wins. Tricks taken by seat: 2, 2, 2, "
            "1, 2, 1. Bids by seat: 2, 3, 2, 1, 2, 0, so seats 0, 2, 3 and 4 make their bids "
            "(40, 40, 30, 40) and seats 1 and 5 miss by 1 (-10). Earlier rounds gave 10 to "
            "60 points in round 1 and 0 since, so the final scores are 50, 10, 70, 70, 90 "
            "and 50."
        ),
        hands=(
            "R6 R7 B3 B8 G5 G10 Y2 Y12 J1 W4",
            "R3 R8 B4 B12 G1 G11 Y3 Y9 B13 J3",
            "R4 R9 B5 B9 G6 G7 Y4 Y10 R13 W2",
            "R5 R12 B1 B10 G2 G8 Y5 Y11 G13 W1",
            "R1 R10 B2 B11 G3 G12 Y6 Y7 Y13 J4",
            "R2 R11 B6 B7 G4 G9 Y1 Y8 J2 W3",
        ),
        turned_up=None,
        trump=None,
        bids=(2, 3, 2, 1, 2, 0),
        tricks=(
            "R1 R2 R6 R3 R4 R5",
            "R7 R8 R9 R12 R10 R11",
            "B1 B2 B6 B3 B4 B5",
            "B7 B8 B12 B9 B10 B11",
            "G1 G6 G2 G3 G4 G5",
            "G7 G8 G12 G9 G10 G11",
            "Y6 Y1 Y2 Y3 Y4 Y5",
            "Y7 Y8 Y12 Y9 Y10 Y11",
            "J1 B13 R13 G13 Y13 J2",
            "J3 W2 W1 J4 W3 W4",
        ),
        winners=(0, 3, 5, 1, 2, 4, 4, 0, 1, 2),
        points=(40, -10, 40, 30, 40, -10),
        earlier_scores=((10, 20, 30, 40, 50, 60), *((0,) * 6,) * 8),
    ),
]

FINAL_SCORES = {"final-round": (50, 10, 70, 70, 90, 50)}
"""The game's final scores, worked out by hand, for the cases that end the game."""


_PLAY = re.compile(r"(\w+)(?:\(not (\w+(?:,\w+)*)\))?")
"""One card of a trick, with the cards refused in its place, if any."""


def cards(text: str) -> tuple[int, ...]:
    """Return the card IDs of space-separated card strings, ignoring refused cards."""
    return tuple(card for card, _ in plays(text))


def plays(trick: str) -> list[tuple[int, tuple[int, ...]]]:
    """Return each card of a trick with the cards that must be refused in its place."""
    result = []
    # Split on spaces, but not the one inside a (not ...) marker.
    for token in re.split(r" +(?![^(]*\))", trick.strip()):
        match = _PLAY.fullmatch(token)
        assert match is not None, f"not a card: {token!r}"
        card, refused = match.groups()
        result.append(
            (parse_card(card), tuple(parse_card(c) for c in (refused or "").split(",") if c))
        )
    return result


def earlier_scores(case: GoldenRound) -> tuple[tuple[int, ...], ...]:
    """Return a case's earlier round scores, with None meaning 0 in every round."""
    if case.earlier_scores is not None:
        return case.earlier_scores
    return ((0,) * case.num_players,) * (case.round_number - 1)


def start_state(case: GoldenRound) -> GameState:
    """Return the state at the start of a case's round, before trump is chosen or anyone bids.

    Every card not in a hand or turned up is undealt.
    """
    n, r = case.num_players, case.round_number
    hands = tuple(cards(hand) for hand in case.hands)
    turned_up = None if case.turned_up is None else parse_card(case.turned_up)
    used = {card for hand in hands for card in hand} | {turned_up}
    history = earlier_scores(case)
    wizard_up = turned_up is not None and is_wizard(turned_up)
    return GameState(
        seed=0,
        num_players=n,
        round_number=r,
        dealer=dealer(n, r),
        phase=Phase.CHOOSE_TRUMP if wizard_up else Phase.BID,
        hands=hands,
        undealt=tuple(card for card in DECK if card not in used),
        turned_up=turned_up,
        trump=None if wizard_up else trump_suit(turned_up),
        bids=(None,) * n,
        current_trick=None,
        trick_history=(),
        tricks_won=(0,) * n,
        scores=tuple(sum(row[seat] for row in history) for seat in range(n)),
        round_scores=history,
        to_act=dealer(n, r) if wizard_up else first_player(n, r),
    )


class ReferenceGame:
    """A game played by the reference engine."""

    def __init__(self, state: GameState) -> None:
        self._state = state

    def state(self) -> GameState:
        """Return the current state."""
        return self._state

    def take(self, action: Action) -> GameState:
        """Take an action and return the new state."""
        self._state = apply(self._state, action)
        return self._state


class FastGame:
    """A game played by the fast engine, in the same arrays from start to end."""

    def __init__(self, state: GameState) -> None:
        self._arrays = from_game_states([state])

    def state(self) -> GameState:
        """Return the current state."""
        return to_game_state(self._arrays, 0)

    def take(self, action: Action) -> GameState:
        """Take an action and return the new state."""
        step(self._arrays, 0, encode_action(action))
        return self.state()


type Game = ReferenceGame | FastGame


def play_to_last_card(case: GoldenRound, game: Game) -> PlayCard:
    """Play a case's round up to its last card, checking every step on the way.

    Args:
        case: The case.
        game: A game at the case's start state. It is left just before the
            round's last card.

    Returns:
        The round's last card.
    """
    n, r = case.num_players, case.round_number
    state = game.state()
    assert state == start_state(case)

    if state.phase == Phase.CHOOSE_TRUMP:
        assert case.trump is not None, "a Wizard is turned up, so the case must choose trump"
        assert state.to_act == state.dealer
        state = game.take(ChooseTrump(case.trump))
    assert state.phase == Phase.BID
    assert state.trump == case.trump

    for seat in bidding_order(n, r):
        assert state.to_act == seat
        state = game.take(PlaceBid(case.bids[seat]))
    assert state.phase == Phase.PLAY

    leader = first_player(n, r)
    won = [0] * n
    for number, (trick, winner) in enumerate(zip(case.tricks, case.winners, strict=True)):
        played = cards(trick)
        for position, (card, refused) in enumerate(plays(trick)):
            assert state.to_act == (leader + position) % n, f"trick {number + 1}, {trick}"
            for bad in refused:
                assert bad in state.hands[state.to_act], f"{trick}: the refused card is not held"
                with pytest.raises(ValueError, match="not legal"):
                    game.take(PlayCard(bad))
                assert game.state() == state
            if number == r - 1 and position == n - 1:
                return PlayCard(card)
            state = game.take(PlayCard(card))
            validate_state(state)

        won[winner] += 1
        assert state.trick_history[-1] == Trick(leader=leader, cards=played)
        assert state.tricks_won == tuple(won), f"trick {number + 1}, {trick}"
        assert state.current_trick == Trick(leader=winner, cards=())
        leader = winner

    pytest.fail("the case has fewer tricks than the round")


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_case_is_well_formed(case: GoldenRound) -> None:
    assert len(case.tricks) == case.round_number
    assert len(case.winners) == case.round_number
    assert len(case.bids) == case.num_players
    assert len(case.points) == case.num_players
    assert all(len(cards(hand)) == case.round_number for hand in case.hands)
    assert all(len(cards(trick)) == case.num_players for trick in case.tricks)
    assert (case.turned_up is None) == (case.round_number == num_rounds(case.num_players))
    validate_state(start_state(case))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
@pytest.mark.parametrize("engine", [ReferenceGame, FastGame])
def test_round_plays_out_as_worked_out(
    case: GoldenRound, engine: type[ReferenceGame] | type[FastGame]
) -> None:
    game = engine(start_state(case))
    after = game.take(play_to_last_card(case, game))
    validate_state(after)

    assert after.round_scores == (*earlier_scores(case), case.points)
    if case.round_number < num_rounds(case.num_players):
        assert after.round_number == case.round_number + 1
        return

    # The final round ends the game, keeping its last trick and the tricks won.
    assert is_terminal(after)
    won = tuple(case.winners.count(seat) for seat in range(case.num_players))
    assert after.tricks_won == won
    assert after.trick_history[-1].cards == cards(case.tricks[-1])
    assert returns(after) == FINAL_SCORES[case.name]


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_every_trick_goes_to_the_worked_out_winner(case: GoldenRound) -> None:
    """Check each trick with tricks.trick_winner, the last one included.

    The engine's result for the round's last trick is seen only in the
    scores, so if those are wrong, this test says which trick is to blame.
    """
    leader = first_player(case.num_players, case.round_number)
    for number, (trick, winner) in enumerate(zip(case.tricks, case.winners, strict=True)):
        assert trick_winner(cards(trick), leader, case.trump) == winner, f"trick {number + 1}"
        leader = winner
