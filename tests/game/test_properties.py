"""Property tests for the game engine, over whole games.

Hypothesis picks the player count, the game seed and every action choice,
then each test plays the game from new_game to the end and checks a property
at every step:

- Cards are conserved (#19): every state holds each of the 60 cards exactly
  once, and a played card moves from the player's hand to the trick.
- Every legal action leads to a valid state (#20): a state that is not
  terminal always has a legal action, legal actions give valid states,
  illegal ones are rejected, and every game ends after the expected number
  of actions.
- Scoring is correct (#21): each round's points, worked out here from the
  bids and trick winners, match the engine's, and returns() is their sum.

The checks here are written independently of validate_state and
scoring.round_score, so a bug shared by the engine and its own validation
still shows up. Trying every action at every step is too slow to repeat for
each Hypothesis example, so the Hypothesis tests sample a few other actions
per step, and test_exhaustive_actions tries all of them on one seeded game per
player count.
"""

import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from alphaansage.game.actions import (
    MAX_BID,
    NUM_ACTIONS,
    Action,
    PlaceBid,
    PlayCard,
    apply,
    decode_action,
    is_terminal,
    legal_actions,
    returns,
)
from alphaansage.game.bidding import Bid
from alphaansage.game.cards import DECK, NUM_CARDS, is_wizard
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, num_rounds
from alphaansage.game.state import GameState, Phase, new_game, start_round, validate_state
from alphaansage.game.tricks import trick_winner

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))

ALL_ACTIONS: tuple[Action, ...] = tuple(decode_action(i) for i in range(NUM_ACTIONS))
"""Every action with an ID."""

OUT_OF_RANGE_ACTIONS: tuple[Action, ...] = (
    PlayCard(-1),
    PlayCard(NUM_CARDS),
    PlaceBid(-1),
    PlaceBid(MAX_BID + 1),
)
"""Actions that have no ID, which apply must reject in every state."""

SAMPLED_ILLEGAL = 3
"""How many illegal actions to try at each step of a Hypothesis game."""

SAMPLED_LEGAL = 2
"""How many legal actions, besides the one taken, to try at each step."""

# Each example is a whole game of up to ~700 actions, so it can take well over
# the default 200 ms deadline on a slow machine, and 50 games (tens of
# thousands of states) per test is plenty, in any profile.
whole_game = settings(deadline=None, max_examples=50)

players = st.integers(MIN_PLAYERS, MAX_PLAYERS)
seeds = st.integers(0, 2**32 - 1)
# The actions are chosen by a random.Random seeded from this, rather than by
# st.randoms(): a game makes hundreds of choices, and having Hypothesis record
# each one is slow and trips its large_base_example health check. A failing
# example still reproduces exactly from the three numbers it prints.
choice_seeds = st.integers(0, 2**32 - 1)


# ---------------------------------------------------------------- helpers


@dataclass(frozen=True)
class Step:
    """One action of a game: the state it was taken in and the state it gave."""

    before: GameState
    action: Action
    after: GameState

    @property
    def ends_round(self) -> bool:
        """Whether the action ended a round (and so the game, in the final round)."""
        return is_terminal(self.after) or self.after.round_number != self.before.round_number


def play(num_players: int, seed: int, chooser: random.Random) -> Iterator[Step]:
    """Play a game from new_game to the end, choosing each action with chooser."""
    state = new_game(num_players, seed)
    while not is_terminal(state):
        action = chooser.choice(legal_actions(state))
        after = apply(state, action)
        yield Step(state, action, after)
        state = after


def cards_in(state: GameState) -> list[int]:
    """Return every card a state holds, wherever it is, as an unsorted list."""
    cards = [card for hand in state.hands for card in hand]
    cards.extend(state.undealt)
    if state.turned_up is not None:
        cards.append(state.turned_up)
    if state.current_trick is not None:
        cards.extend(state.current_trick.cards)
    for trick in state.trick_history:
        cards.extend(trick.cards)
    return cards


def has_played_to_current_trick(state: GameState, seat: int) -> bool:
    """Return whether seat has already played a card to the trick in progress."""
    assert state.current_trick is not None
    return (seat - state.current_trick.leader) % state.num_players < len(state.current_trick.cards)


def check_invariants(state: GameState) -> None:
    """Assert the invariants #20 names, worked out independently of validate_state."""
    n, r = state.num_players, state.round_number

    assert sum(state.tricks_won) == len(state.trick_history)

    if state.phase in (Phase.CHOOSE_TRUMP, Phase.BID):
        assert [len(hand) for hand in state.hands] == [r] * n
    elif state.phase == Phase.PLAY:
        played = len(state.trick_history)
        for seat, hand in enumerate(state.hands):
            expected = r - played - has_played_to_current_trick(state, seat)
            assert len(hand) == expected, f"seat {seat} holds {len(hand)}, not {expected}"
    else:
        assert all(hand == () for hand in state.hands)


def assert_rejected(state: GameState, action: Action) -> None:
    """Assert that apply rejects an illegal action."""
    with pytest.raises(ValueError, match="not legal"):
        apply(state, action)


def check_actions(state: GameState, legal: tuple[Action, ...], illegal: tuple[Action, ...]) -> None:
    """Assert that the legal actions give valid states and the illegal ones are rejected."""
    for action in legal:
        after = apply(state, action)
        validate_state(after)
        check_invariants(after)
    for action in illegal:
        assert_rejected(state, action)


def illegal_actions(state: GameState) -> tuple[Action, ...]:
    """Return every action that is not legal in a state, including those with no ID."""
    legal = set(legal_actions(state))
    return tuple(a for a in ALL_ACTIONS if a not in legal) + OUT_OF_RANGE_ACTIONS


def wizard_rounds(num_players: int, seed: int) -> int:
    """Return how many rounds of a game turn up a Wizard, so the dealer chooses trump.

    The deal of a round depends only on the seed and the round number, so the
    scores passed to start_round make no difference.
    """
    count = 0
    for r in range(1, num_rounds(num_players) + 1):
        zeros = ((0,) * num_players,) * (r - 1)
        turned_up = start_round(num_players, seed, r, zeros).turned_up
        count += turned_up is not None and is_wizard(turned_up)
    return count


def expected_points(bid: Bid, won: int) -> int:
    """Return a round's points from the rulebook, independently of scoring.round_score."""
    if bid == won:
        return 20 + 10 * won
    return -10 * abs(bid - won)


# ------------------------------------------------- #19: cards are conserved


@whole_game
@given(players, seeds, choice_seeds)
def test_every_state_holds_each_card_exactly_once(
    num_players: int, seed: int, choice_seed: int
) -> None:
    chooser = random.Random(choice_seed)
    assert sorted(cards_in(new_game(num_players, seed))) == list(DECK)
    for step in play(num_players, seed, chooser):
        assert sorted(cards_in(step.after)) == list(DECK), f"after {step.action!r}"


@whole_game
@given(players, seeds, choice_seeds)
def test_cards_move_only_from_hand_to_trick(num_players: int, seed: int, choice_seed: int) -> None:
    chooser = random.Random(choice_seed)
    for step in play(num_players, seed, chooser):
        before, after = step.before, step.after
        if step.ends_round:
            continue  # The next round is dealt from a fresh deck.

        # Nothing an action does touches the undealt or turned-up cards.
        assert after.undealt == before.undealt
        assert after.turned_up == before.turned_up

        if not isinstance(step.action, PlayCard):
            assert after.hands == before.hands
            continue
        card, seat = step.action.card, before.to_act
        assert seat is not None
        assert card in before.hands[seat]
        assert card not in after.hands[seat]
        assert sorted(after.hands[seat]) == sorted(c for c in before.hands[seat] if c != card)
        for other in range(num_players):
            if other != seat:
                assert after.hands[other] == before.hands[other]

        # The card is now the last card of the trick in progress, or of the
        # trick it just completed.
        assert after.current_trick is not None
        trick = after.current_trick if after.current_trick.cards else after.trick_history[-1]
        assert trick.cards[-1] == card


# ------------------------------------- #20: legal actions lead to valid states


@whole_game
@given(players, seeds, choice_seeds)
def test_legal_actions_give_valid_states_and_illegal_ones_are_rejected(
    num_players: int, seed: int, choice_seed: int
) -> None:
    chooser = random.Random(choice_seed)
    state = new_game(num_players, seed)
    validate_state(state)
    check_invariants(state)

    for step in play(num_players, seed, chooser):
        legal = legal_actions(step.before)
        assert legal, "a state that is not terminal must have a legal action"
        assert len(set(legal)) == len(legal), "legal actions must not repeat"
        assert not is_terminal(step.before)

        others = [a for a in legal if a != step.action]
        illegal = illegal_actions(step.before)
        check_actions(
            step.before,
            (step.action, *chooser.sample(others, min(SAMPLED_LEGAL, len(others)))),
            tuple(chooser.sample(illegal, SAMPLED_ILLEGAL)),
        )
        state = step.after

    # The game is over: nothing more is legal.
    assert is_terminal(state)
    assert legal_actions(state) == ()
    for action in ALL_ACTIONS + OUT_OF_RANGE_ACTIONS:
        assert_rejected(state, action)


@whole_game
@given(players, seeds, choice_seeds)
def test_game_ends_after_expected_number_of_actions(
    num_players: int, seed: int, choice_seed: int
) -> None:
    chooser = random.Random(choice_seed)
    # Each round: a trump choice if a Wizard is turned up, one bid per seat,
    # then round_number cards from every seat.
    rounds = range(1, num_rounds(num_players) + 1)
    expected = wizard_rounds(num_players, seed) + sum(num_players * (1 + r) for r in rounds)

    steps = list(play(num_players, seed, chooser))

    assert len(steps) == expected
    assert [step.ends_round for step in steps].count(True) == num_rounds(num_players)
    assert steps[-1].after.round_number == num_rounds(num_players)


@pytest.mark.parametrize("num_players", PLAYER_COUNTS)
def test_exhaustive_actions(num_players: int) -> None:
    """Try every legal and every illegal action at every step of one seeded game."""
    for step in play(num_players, seed=0, chooser=random.Random(0)):
        check_actions(step.before, legal_actions(step.before), illegal_actions(step.before))


# --------------------------------------------------- #21: scoring is correct


@dataclass
class RoundRecord:
    """What a round's score depends on: the bids, and who won each trick."""

    bids: tuple[Bid, ...] = ()
    winners: list[int] = field(default_factory=list)


def record_rounds(steps: Iterable[Step]) -> list[RoundRecord]:
    """Record each round's bids and trick winners from a game's steps.

    Each trick winner is worked out with tricks.trick_winner from the cards
    played, then checked against the engine's credit for the trick wherever
    the next state shows it: every trick except the last of a round that is
    followed by another round, whose result is seen only in its score.
    """
    rounds = [RoundRecord()]
    for step in steps:
        before, after = step.before, step.after
        record = rounds[-1]
        if not isinstance(step.action, PlayCard):
            assert not step.ends_round, "a round can only end on a card"
            continue

        record.bids = tuple(bid for bid in before.bids if bid is not None)
        assert len(record.bids) == before.num_players, "everyone bids before play"

        trick = before.current_trick
        assert trick is not None
        cards = (*trick.cards, step.action.card)
        if len(cards) == before.num_players:
            winner = trick_winner(cards, trick.leader, before.trump)
            record.winners.append(winner)
            if not step.ends_round or is_terminal(after):
                assert after.tricks_won[winner] == before.tricks_won[winner] + 1
            if not step.ends_round:
                assert after.current_trick is not None
                assert after.current_trick.leader == winner

        if step.ends_round and not is_terminal(after):
            rounds.append(RoundRecord())
    return rounds


@whole_game
@given(players, seeds, choice_seeds)
def test_round_scores_match_bids_and_tricks(num_players: int, seed: int, choice_seed: int) -> None:
    chooser = random.Random(choice_seed)
    steps = list(play(num_players, seed, chooser))
    rounds = record_rounds(steps)
    final = steps[-1].after

    assert len(rounds) == num_rounds(num_players)
    expected_rows = []
    for r, record in enumerate(rounds, start=1):
        assert len(record.winners) == r, f"round {r} must have {r} tricks"
        won = [record.winners.count(seat) for seat in range(num_players)]
        expected_rows.append(
            tuple(expected_points(bid, w) for bid, w in zip(record.bids, won, strict=True))
        )

    assert final.round_scores == tuple(expected_rows)


@whole_game
@given(players, seeds, choice_seeds)
def test_scores_change_only_when_a_round_ends(
    num_players: int, seed: int, choice_seed: int
) -> None:
    chooser = random.Random(choice_seed)
    for step in play(num_players, seed, chooser):
        before, after = step.before, step.after
        if step.ends_round:
            assert after.round_scores[:-1] == before.round_scores
            assert len(after.round_scores) == len(before.round_scores) + 1
        else:
            assert after.round_scores == before.round_scores
            assert after.scores == before.scores
        totals = tuple(sum(row[seat] for row in after.round_scores) for seat in range(num_players))
        assert after.scores == totals


@whole_game
@given(players, seeds, choice_seeds)
def test_returns_is_the_sum_of_round_scores(num_players: int, seed: int, choice_seed: int) -> None:
    chooser = random.Random(choice_seed)
    *_, last = play(num_players, seed, chooser)
    final = last.after

    totals = tuple(sum(row[seat] for row in final.round_scores) for seat in range(num_players))
    assert returns(final) == totals
    assert len(returns(final)) == num_players
