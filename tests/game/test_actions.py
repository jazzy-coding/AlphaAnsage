"""Unit tests for alphaansage.game.actions.

Card actions take IDs 0-59 (the card ID itself), bids 0-20 take 60-80 and the
four trump choices take 81-84.

The step API tests use hand-built states for 3 players in round 2, dealt from
the unshuffled deck: seat 1 deals, seat 2 bids and leads first, the bidding
order is (2, 0, 1), the hands are ((1, 4), (2, 5), (0, 3)) and R6 is turned
up, so red is trump. wizard_deck() turns up a Wizard instead.

The card-play tests use hand-built PLAY states for 3 players, with B9 turned
up so blue is trump. The hand-checked round is round 4: seat 0 deals and
seat 1 leads the first trick. Its last card scores it and deals round 5.

Hand-built states carry earlier rounds' points from round_history, so their
scores are the totals of their round_scores.

The full-game tests play seeded random games to the end at every player
count.
"""

import dataclasses
import itertools
import random
from collections.abc import Sequence
from functools import cache
from typing import Any

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from alphaansage.game.actions import (
    BID_OFFSET,
    CARD_OFFSET,
    MAX_BID,
    NUM_ACTIONS,
    NUM_BIDS,
    NUM_TRUMP_CHOICES,
    TRUMP_OFFSET,
    Action,
    ChooseTrump,
    PlaceBid,
    PlayCard,
    apply,
    decode_action,
    encode_action,
    is_terminal,
    legal_actions,
    returns,
)
from alphaansage.game.bidding import bidding_order
from alphaansage.game.cards import DECK, NUM_CARDS, Suit, is_wizard, parse_card
from alphaansage.game.dealing import deal, trump_suit
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, dealer, first_player, num_rounds
from alphaansage.game.scoring import round_score
from alphaansage.game.state import (
    GameState,
    Phase,
    Trick,
    new_game,
    start_round,
    validate_state,
)
from alphaansage.game.tricks import legal_plays, trick_winner

ALL_ACTIONS: list[Action] = [
    *(PlayCard(card) for card in DECK),
    *(PlaceBid(tricks) for tricks in range(MAX_BID + 1)),
    *(ChooseTrump(suit) for suit in Suit),
]

action_ids = st.integers(0, NUM_ACTIONS - 1)
valid_players = st.integers(MIN_PLAYERS, MAX_PLAYERS)
seeds = st.integers(0, 2**32 - 1)

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))
WIZARD = parse_card("W1")


# --------------------------------------------------------------- layout
def test_layout_constants() -> None:
    assert CARD_OFFSET == 0
    assert BID_OFFSET == 60
    assert TRUMP_OFFSET == 81
    assert NUM_ACTIONS == 85
    assert MAX_BID == 20
    assert NUM_BIDS == 21
    assert NUM_TRUMP_CHOICES == 4


def test_max_bid_is_the_largest_hand() -> None:
    assert num_rounds(MIN_PLAYERS) == MAX_BID


def test_segments_are_contiguous_and_fill_the_space() -> None:
    assert CARD_OFFSET + NUM_CARDS == BID_OFFSET
    assert BID_OFFSET + NUM_BIDS == TRUMP_OFFSET
    assert TRUMP_OFFSET + NUM_TRUMP_CHOICES == NUM_ACTIONS


def test_every_action_is_listed_once() -> None:
    assert len(ALL_ACTIONS) == NUM_ACTIONS
    assert len(set(ALL_ACTIONS)) == NUM_ACTIONS


# --------------------------------------------------------------- encoding
@pytest.mark.parametrize(
    ("action", "expected"),
    [
        pytest.param(PlayCard(0), 0, id="first-card"),
        pytest.param(PlayCard(parse_card("R7")), parse_card("R7"), id="red-seven"),
        pytest.param(PlayCard(parse_card("W4")), 59, id="last-card"),
        pytest.param(PlaceBid(0), 60, id="bid-zero"),
        pytest.param(PlaceBid(5), 65, id="bid-five"),
        pytest.param(PlaceBid(20), 80, id="bid-max"),
        pytest.param(ChooseTrump(Suit.RED), 81, id="trump-red"),
        pytest.param(ChooseTrump(Suit.BLUE), 82, id="trump-blue"),
        pytest.param(ChooseTrump(Suit.GREEN), 83, id="trump-green"),
        pytest.param(ChooseTrump(Suit.YELLOW), 84, id="trump-yellow"),
    ],
)
def test_encode_known_actions(action: Action, expected: int) -> None:
    assert encode_action(action) == expected


@pytest.mark.parametrize("card", DECK)
def test_card_action_id_is_the_card_id(card: int) -> None:
    assert encode_action(PlayCard(card)) == card


def test_encoded_ids_are_distinct_and_cover_the_space() -> None:
    ids = [encode_action(action) for action in ALL_ACTIONS]
    assert sorted(ids) == list(range(NUM_ACTIONS))


def test_each_kind_stays_in_its_segment() -> None:
    for action in ALL_ACTIONS:
        action_id = encode_action(action)
        match action:
            case PlayCard():
                assert CARD_OFFSET <= action_id < BID_OFFSET
            case PlaceBid():
                assert BID_OFFSET <= action_id < TRUMP_OFFSET
            case ChooseTrump():
                assert TRUMP_OFFSET <= action_id < NUM_ACTIONS


# --------------------------------------------------------------- round trips
@pytest.mark.parametrize("action", ALL_ACTIONS, ids=str)
def test_every_action_round_trips(action: Action) -> None:
    assert decode_action(encode_action(action)) == action


@given(action_ids)
def test_every_id_round_trips(action_id: int) -> None:
    assert encode_action(decode_action(action_id)) == action_id


@pytest.mark.parametrize(
    ("action_id", "expected"),
    [
        pytest.param(0, PlayCard(0), id="first-card"),
        pytest.param(59, PlayCard(59), id="last-card"),
        pytest.param(60, PlaceBid(0), id="bid-zero"),
        pytest.param(80, PlaceBid(20), id="bid-max"),
        pytest.param(81, ChooseTrump(Suit.RED), id="trump-red"),
        pytest.param(84, ChooseTrump(Suit.YELLOW), id="trump-yellow"),
    ],
)
def test_decode_segment_boundaries(action_id: int, expected: Action) -> None:
    assert decode_action(action_id) == expected


# --------------------------------------------------------------- bad input
@pytest.mark.parametrize("action_id", [-1, NUM_ACTIONS, NUM_ACTIONS + 10, -100])
def test_decode_out_of_range_raises(action_id: int) -> None:
    with pytest.raises(ValueError, match="action ID"):
        decode_action(action_id)


@pytest.mark.parametrize("card", [-1, NUM_CARDS, 100])
def test_encode_bad_card_raises(card: int) -> None:
    with pytest.raises(ValueError, match="card"):
        encode_action(PlayCard(card))


@pytest.mark.parametrize("tricks", [-1, MAX_BID + 1, 50])
def test_encode_bad_bid_raises(tricks: int) -> None:
    with pytest.raises(ValueError, match="bid"):
        encode_action(PlaceBid(tricks))


# --------------------------------------------------------------- step API: helpers
UNCHANGED_BY_BIDDING = (
    "seed",
    "num_players",
    "round_number",
    "dealer",
    "hands",
    "undealt",
    "turned_up",
    "trick_history",
    "tricks_won",
    "scores",
    "round_scores",
)


def round_history(rounds: int) -> tuple[tuple[int, ...], ...]:
    """Return the points of the first rounds of a 3-player game, one row per round.

    In round r seat 0 bids 1 and takes it (30), seat 1 bids 1 and takes
    nothing (-10), and seat 2 bids 0 and takes r - 1 tricks (20, then
    -10 * (r - 1)).
    """
    return tuple((30, -10, 20 if r == 1 else -10 * (r - 1)) for r in range(1, rounds + 1))


def zero_history(players: int, round_number: int) -> tuple[tuple[int, ...], ...]:
    """Return a round_scores of 0 points in every round before round_number."""
    return ((0,) * players,) * (round_number - 1)


def totals(round_scores: Sequence[Sequence[int]], players: int = 3) -> tuple[int, ...]:
    """Return each seat's total over the rows of a round_scores."""
    return tuple(sum(row[seat] for row in round_scores) for seat in range(players))


def round_score_rows(players: int, round_number: int) -> st.SearchStrategy[list[list[int]]]:
    """Draw arbitrary points for every round before round_number, one row per round."""
    row = st.lists(st.integers(-200, 200), min_size=players, max_size=players)
    return st.lists(row, min_size=round_number - 1, max_size=round_number - 1)


@st.composite
def round_starts(draw: st.DrawFn) -> GameState:
    """Draw the start of any round of any game, with arbitrary earlier round scores."""
    players = draw(valid_players)
    round_number = draw(st.integers(1, num_rounds(players)))
    rows = draw(round_score_rows(players, round_number))
    return start_round(players, draw(seeds), round_number, rows)


@st.composite
def final_round_starts(draw: st.DrawFn) -> GameState:
    """Draw the start of the final round of any game, with arbitrary earlier round scores."""
    players = draw(valid_players)
    final = num_rounds(players)
    rows = draw(round_score_rows(players, final))
    return start_round(players, draw(seeds), final, rows)


def wizard_deck() -> tuple[int, ...]:
    """Return a full deck that turns up a Wizard for 3 players in round 2."""
    deck = [card for card in DECK if card != WIZARD]
    deck.insert(6, WIZARD)
    return tuple(deck)


def bid_state(deck: tuple[int, ...] = DECK, **changes: Any) -> GameState:
    """Return a BID state for 3 players in round 2 with no bids, then apply changes.

    With a Wizard turned up, trump is set to blue, as if the dealer had
    chosen it.
    """
    dealt = deal(deck, 3, 2)
    assert dealt.turned_up is not None
    turned_up = dealt.turned_up
    state = GameState(
        seed=0,
        num_players=3,
        round_number=2,
        dealer=1,
        phase=Phase.BID,
        hands=dealt.hands,
        undealt=tuple(deck[7:]),
        turned_up=turned_up,
        trump=Suit.BLUE if is_wizard(turned_up) else trump_suit(turned_up),
        bids=(None, None, None),
        current_trick=None,
        trick_history=(),
        tricks_won=(0, 0, 0),
        scores=totals(round_history(1)),
        round_scores=round_history(1),
        to_act=2,
    )
    return dataclasses.replace(state, **changes)


def choose_trump_state(**changes: Any) -> GameState:
    """Return a CHOOSE_TRUMP state with the dealer (seat 1) to act, then apply changes."""
    state = bid_state(wizard_deck(), phase=Phase.CHOOSE_TRUMP, trump=None, to_act=1)
    return dataclasses.replace(state, **changes)


FINISHED_ROUND_SCORES = (*round_history(19), (120, 70, 70))


def finished_state() -> GameState:
    """Return a FINISHED state for 3 players: every card played in round 20.

    The final round's bids of (10, 5, 5) were all made.
    """
    return GameState(
        seed=0,
        num_players=3,
        round_number=20,
        dealer=1,
        phase=Phase.FINISHED,
        hands=((), (), ()),
        undealt=(),
        turned_up=None,
        trump=None,
        bids=(10, 5, 5),
        current_trick=None,
        trick_history=tuple(Trick(leader=0, cards=DECK[i : i + 3]) for i in range(0, 60, 3)),
        tricks_won=(10, 5, 5),
        scores=totals(FINISHED_ROUND_SCORES),
        round_scores=FINISHED_ROUND_SCORES,
        to_act=None,
    )


def find_seed(players: int, round_number: int, *, wizard: bool) -> int:
    """Return the first seed whose deal for the round turns up a Wizard, or does not."""
    zeros = zero_history(players, round_number)
    for seed in range(10_000):
        turned_up = start_round(players, seed, round_number, zeros).turned_up
        if (turned_up is not None and is_wizard(turned_up)) == wizard:
            return seed
    raise AssertionError("no such seed")  # pragma: no cover


def play_to_bidding_end(state: GameState, rng: random.Random) -> list[GameState]:
    """Take random legal actions until the round reaches PLAY.

    Returns every state passed through, the start and the end included.
    """
    states = [state]
    while states[-1].phase != Phase.PLAY:
        states.append(apply(states[-1], rng.choice(legal_actions(states[-1]))))
    return states


def play_round(state: GameState, rng: random.Random) -> list[GameState]:
    """Take random legal actions until the round ends.

    Returns every state passed through. states[:-1] are the states of the
    round, from the start to the one before its last card; states[-1] is what
    that card leads to: the start of the next round, or the finished game.
    """
    states = [state]
    while True:
        after = apply(states[-1], rng.choice(legal_actions(states[-1])))
        states.append(after)
        if after.round_number != state.round_number or after.phase == Phase.FINISHED:
            return states


def last_trick(before: GameState) -> Trick:
    """Return the round's last trick, completed by the one card left in a hand."""
    assert before.current_trick is not None
    (card,) = (card for hand in before.hands for card in hand)
    return Trick(before.current_trick.leader, (*before.current_trick.cards, card))


def round_points(before: GameState) -> tuple[int, ...]:
    """Return each seat's points for a round, from the state before its last card."""
    trick = last_trick(before)
    won = list(before.tricks_won)
    won[trick_winner(trick.cards, trick.leader, before.trump)] += 1
    bids = [bid for bid in before.bids if bid is not None]
    assert len(bids) == before.num_players
    return tuple(round_score(bid, tricks) for bid, tricks in zip(bids, won, strict=True))


@cache
def play_game(players: int, seed: int, play_seed: int) -> tuple[GameState, ...]:
    """Play a game to the end with random legal actions, chosen by an RNG seeded with play_seed.

    Returns every state passed through, from new_game to the finished game.
    The result is cached, so the full-game tests share their games.
    """
    rng = random.Random(play_seed)
    states = [new_game(players, seed)]
    while not is_terminal(states[-1]):
        states.append(apply(states[-1], rng.choice(legal_actions(states[-1]))))
    return tuple(states)


def first_state_of_each_round(game: Sequence[GameState]) -> dict[int, GameState]:
    """Return the first state of each round of a game, keyed by round number."""
    firsts: dict[int, GameState] = {}
    for state in game:
        firsts.setdefault(state.round_number, state)
    return firsts


def cards(text: str) -> tuple[int, ...]:
    """Return the card IDs for space-separated card strings, such as "R7 W1"."""
    return tuple(parse_card(word) for word in text.split())


def plays(text: str) -> tuple[PlayCard, ...]:
    """Return a PlayCard for each card in text, in ascending order of card ID."""
    return tuple(PlayCard(card) for card in sorted(cards(text)))


def play_state(
    hands: Sequence[str], trick: str = "", turned_up: str = "B9", **changes: Any
) -> GameState:
    """Return a PLAY state for 3 players in the round's first trick, then apply changes.

    Args:
        hands: Each seat's hand, as space-separated card strings.
        trick: The cards already played to the first trick, which the seat
            left of the dealer led. They are not in the hands.
        turned_up: The turned-up card, which sets trump.
        **changes: Fields to replace afterwards.

    The round is the largest hand size: a seat yet to play this trick holds
    round_number cards. Every seat has bid, and the seat after the last card
    played acts. The earlier rounds were scored as round_history.
    """
    held = tuple(cards(hand) for hand in hands)
    played = cards(trick)
    up = parse_card(turned_up)
    round_number = max(len(hand) for hand in held)
    lead = first_player(3, round_number)
    used = {up, *played, *(card for hand in held for card in hand)}
    state = GameState(
        seed=0,
        num_players=3,
        round_number=round_number,
        dealer=dealer(3, round_number),
        phase=Phase.PLAY,
        hands=held,
        undealt=tuple(card for card in DECK if card not in used),
        turned_up=up,
        trump=trump_suit(up),
        bids=(1, 0, 1),
        current_trick=Trick(leader=lead, cards=played),
        trick_history=(),
        tricks_won=(0, 0, 0),
        scores=totals(round_history(round_number - 1)),
        round_scores=round_history(round_number - 1),
        to_act=(lead + len(played)) % 3,
    )
    return dataclasses.replace(state, **changes)


# The hand-checked round: 3 players, round 4, blue trump, seat 1 leads first.
ROUND_HANDS = ("R5 B2 W1 G7", "R10 R3 J1 Y4", "G12 B11 R1 Y13")

# Each card play in order: the seat to act, its legal cards, and the card played.
ROUND_PLAYS = [
    # Trick 1, led by seat 1: red is led, and R5 is the highest red.
    (1, "J1 R3 R10 Y4", "R3"),
    (2, "R1", "R1"),  # Must follow red.
    (0, "R5 W1", "R5"),  # Must follow red, but a Wizard is always legal.
    # Trick 2, led by seat 0: green is led, and G12 is the highest green.
    (0, "W1 B2 G7", "G7"),
    (1, "J1 R10 Y4", "Y4"),  # No green, so any card.
    (2, "G12", "G12"),
    # Trick 3, led by seat 2: yellow is led, but B2 is trump and wins.
    (2, "B11 Y13", "Y13"),
    (0, "W1 B2", "B2"),
    (1, "J1 R10", "J1"),
    # Trick 4, led by seat 0: the Wizard beats the trump played after it.
    (0, "W1", "W1"),
    (1, "R10", "R10"),
    (2, "B11", "B11"),
]

ROUND_TRICKS = (
    Trick(leader=1, cards=cards("R3 R1 R5")),
    Trick(leader=0, cards=cards("G7 Y4 G12")),
    Trick(leader=2, cards=cards("Y13 B2 J1")),
    Trick(leader=0, cards=cards("W1 R10 B11")),
)
ROUND_WINNERS = (0, 2, 0, 0)

# The bids were (1, 0, 1) and the tricks won (3, 0, 1): seat 0 misses by 2,
# seat 1 makes its 0 and seat 2 makes its 1.
ROUND_POINTS = (-20, 20, 30)

# A hand-checked round 1: seat 0 deals, seat 1 leads and blue is trump.
ONE_CARD_HANDS = ("W1", "R10", "B11")

UNCHANGED_BY_PLAY = (
    "seed",
    "num_players",
    "round_number",
    "dealer",
    "phase",
    "undealt",
    "turned_up",
    "trump",
    "bids",
    "scores",
    "round_scores",
)


def round_5_start() -> GameState:
    """Return what the hand-checked round's last card leads to: round 5, freshly dealt."""
    return start_round(3, 0, 5, (*round_history(3), ROUND_POINTS))


# --------------------------------------------------------------- legal_actions
def test_legal_actions_in_choose_trump_are_every_suit() -> None:
    assert legal_actions(choose_trump_state()) == tuple(ChooseTrump(suit) for suit in Suit)


def test_legal_actions_in_bid_are_zero_to_round_number() -> None:
    assert legal_actions(bid_state()) == (PlaceBid(0), PlaceBid(1), PlaceBid(2))


@given(round_starts())
def test_legal_bids_grow_with_the_round(state: GameState) -> None:
    if state.phase == Phase.CHOOSE_TRUMP:
        state = apply(state, ChooseTrump(Suit.RED))
    expected = tuple(PlaceBid(t) for t in range(state.round_number + 1))
    assert legal_actions(state) == expected


def test_legal_actions_once_finished_are_empty() -> None:
    assert legal_actions(finished_state()) == ()


@given(round_starts(), st.randoms(use_true_random=False))
def test_legal_actions_are_sorted_unique_and_non_empty(
    start: GameState, rng: random.Random
) -> None:
    for state in play_to_bidding_end(start, rng)[:-1]:
        ids = [encode_action(action) for action in legal_actions(state)]
        assert ids
        assert ids == sorted(set(ids))


def test_legal_actions_do_not_change_state() -> None:
    state = bid_state()
    legal_actions(state)
    assert state == bid_state()


# --------------------------------------------------------------- apply: trump choice
@pytest.mark.parametrize("suit", list(Suit))
def test_choosing_trump_sets_it_and_starts_bidding(suit: Suit) -> None:
    before = choose_trump_state()
    after = apply(before, ChooseTrump(suit))
    assert after == dataclasses.replace(before, phase=Phase.BID, trump=suit, to_act=2)
    validate_state(after)


def test_round_with_trump_choice_reaches_play() -> None:
    state = apply(choose_trump_state(), ChooseTrump(Suit.GREEN))
    for bid in (1, 0, 2):  # Seats 2, 0 and 1, in bidding order.
        state = apply(state, PlaceBid(bid))
    assert state.phase == Phase.PLAY
    assert state.trump == Suit.GREEN
    assert state.bids == (0, 2, 1)
    validate_state(state)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_seeded_round_with_trump_choice(players: int) -> None:
    round_number = 3
    seed = find_seed(players, round_number, wizard=True)
    state = start_round(players, seed, round_number, zero_history(players, round_number))
    assert state.phase == Phase.CHOOSE_TRUMP
    states = play_to_bidding_end(state, random.Random(seed))
    assert len(states) == players + 2  # The start, the trump choice, then one bid per seat.
    assert states[1].phase == Phase.BID
    assert states[1].trump is not None


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_seeded_round_without_trump_choice(players: int) -> None:
    round_number = 3
    seed = find_seed(players, round_number, wizard=False)
    state = start_round(players, seed, round_number, zero_history(players, round_number))
    assert state.phase == Phase.BID
    states = play_to_bidding_end(state, random.Random(seed))
    assert len(states) == players + 1  # The start, then one bid per seat.
    assert all(s.trump == state.trump for s in states)


# --------------------------------------------------------------- apply: bidding
def test_first_bid_is_recorded_for_the_seat_left_of_the_dealer() -> None:
    before = bid_state()
    after = apply(before, PlaceBid(1))
    assert after == dataclasses.replace(before, bids=(None, None, 1), to_act=0)
    validate_state(after)


def test_bids_follow_bidding_order() -> None:
    state = apply(bid_state(), PlaceBid(2))
    state = apply(state, PlaceBid(0))
    assert state.bids == (0, None, 2)
    assert state.to_act == 1  # The dealer bids last.
    assert state.phase == Phase.BID
    validate_state(state)


def test_last_bid_starts_play() -> None:
    before = bid_state(bids=(0, None, 2), to_act=1)
    after = apply(before, PlaceBid(1))
    assert after == dataclasses.replace(
        before,
        phase=Phase.PLAY,
        bids=(0, 1, 2),
        current_trick=Trick(leader=2, cards=()),
        to_act=2,
    )
    validate_state(after)


@pytest.mark.parametrize("bid", [0, 1, 2])
def test_every_legal_bid_is_accepted(bid: int) -> None:
    assert apply(bid_state(), PlaceBid(bid)).bids == (None, None, bid)


@given(round_starts(), st.randoms(use_true_random=False))
def test_random_bidding_passes_through_valid_states(start: GameState, rng: random.Random) -> None:
    for state in play_to_bidding_end(start, rng):
        validate_state(state)


@given(round_starts(), st.randoms(use_true_random=False))
def test_bidding_ends_in_play_with_the_first_player_leading(
    start: GameState, rng: random.Random
) -> None:
    end = play_to_bidding_end(start, rng)[-1]
    lead = first_player(start.num_players, start.round_number)
    assert end.phase == Phase.PLAY
    assert all(bid is not None for bid in end.bids)
    assert end.current_trick == Trick(leader=lead, cards=())
    assert end.to_act == lead


@given(round_starts(), st.randoms(use_true_random=False))
def test_every_seat_bids_once_in_bidding_order(start: GameState, rng: random.Random) -> None:
    states = play_to_bidding_end(start, rng)
    bidders = [s.to_act for s in states[:-1] if s.phase == Phase.BID]
    assert bidders == list(bidding_order(start.num_players, start.round_number))


@given(round_starts(), st.randoms(use_true_random=False))
def test_bidding_changes_nothing_but_bids_and_turn(start: GameState, rng: random.Random) -> None:
    end = play_to_bidding_end(start, rng)[-1]
    for name in UNCHANGED_BY_BIDDING:
        assert getattr(end, name) == getattr(start, name), name


@given(round_starts(), st.randoms(use_true_random=False))
def test_apply_is_deterministic(start: GameState, rng: random.Random) -> None:
    state = start
    # Play the round out: its last card also deals the next round.
    while state.round_number == start.round_number and state.phase != Phase.FINISHED:
        action = rng.choice(legal_actions(state))
        assert apply(state, action) == apply(state, action)
        state = apply(state, action)


def test_apply_does_not_change_state() -> None:
    state = bid_state()
    apply(state, PlaceBid(1))
    assert state == bid_state()
    trump_state = choose_trump_state()
    apply(trump_state, ChooseTrump(Suit.RED))
    assert trump_state == choose_trump_state()
    play = play_state(ROUND_HANDS)
    apply(play, PlayCard(parse_card("R3")))
    assert play == play_state(ROUND_HANDS)


# --------------------------------------------------------------- legal_actions: card play
def test_card_play_fixtures_are_valid() -> None:
    validate_state(play_state(ROUND_HANDS))
    validate_state(play_state(("R5 B2 W1 G7", "R10 J1 Y4", "G12 B11 R1 Y13"), trick="R3"))
    validate_state(play_state(ONE_CARD_HANDS))
    validate_state(round_5_start())


def test_leader_may_play_any_card_listed_by_id() -> None:
    # Seat 1 holds R10 R3 J1 Y4: the actions come in card-ID order, not hand order.
    assert legal_actions(play_state(ROUND_HANDS)) == (
        PlayCard(parse_card("J1")),
        PlayCard(parse_card("R3")),
        PlayCard(parse_card("R10")),
        PlayCard(parse_card("Y4")),
    )


def test_follower_must_follow_the_led_suit() -> None:
    state = play_state(("R5 B2 W1 G7", "R10 J1 Y4", "G12 B11 R1 Y13"), trick="R3")
    assert legal_actions(state) == plays("R1")


def test_wizards_and_jesters_may_be_played_instead_of_following() -> None:
    state = play_state(("R5 B2 W1 G7", "R10 J1 Y4", "G12 B11 Y13"), trick="R3 R1")
    assert legal_actions(state) == plays("R5 W1")


def test_follower_without_the_led_suit_may_play_any_card() -> None:
    # Seat 1 led G3, and seat 2 holds no green.
    state = play_state(("R5 B2 W1 G7", "R10 J1 Y4", "B12 B11 R1 Y13"), trick="G3")
    assert state.to_act == 2
    assert legal_actions(state) == plays("B12 B11 R1 Y13")


def test_every_copy_of_a_wizard_and_a_jester_is_listed() -> None:
    # Round 5 with 3 players: seat 2 leads.
    hands = ("R1 R2 R3 R4 R6", "B1 B3 B4 B5 B6", "W1 W2 J1 J2 R5")
    state = play_state(hands, turned_up="G1")
    assert state.to_act == 2
    assert legal_actions(state) == plays("W1 W2 J1 J2 R5")


def test_legal_card_plays_do_not_change_state() -> None:
    state = play_state(ROUND_HANDS)
    legal_actions(state)
    assert state == play_state(ROUND_HANDS)


# --------------------------------------------------------------- apply: card play
def test_playing_a_card_moves_it_from_the_hand_to_the_trick() -> None:
    before = play_state(ROUND_HANDS)
    after = apply(before, PlayCard(parse_card("R3")))
    assert after == dataclasses.replace(
        before,
        hands=(cards("R5 B2 W1 G7"), cards("R10 J1 Y4"), cards("G12 B11 R1 Y13")),
        current_trick=Trick(leader=1, cards=cards("R3")),
        to_act=2,
    )
    validate_state(after)


def test_turn_passes_to_the_left_and_wraps_round_the_table() -> None:
    before = play_state(("R5 B2 W1 G7", "R10 J1 Y4", "G12 B11 R1 Y13"), trick="R3")
    after = apply(before, PlayCard(parse_card("R1")))
    assert after == dataclasses.replace(
        before,
        hands=(cards("R5 B2 W1 G7"), cards("R10 J1 Y4"), cards("G12 B11 Y13")),
        current_trick=Trick(leader=1, cards=cards("R3 R1")),
        to_act=0,
    )
    validate_state(after)


@pytest.mark.parametrize(
    ("seat_1_hand", "trick", "card", "winner"),
    [
        pytest.param("R10 J1 Y4", "R3 R1", "R5", 0, id="last-seat-wins"),
        pytest.param("R3 J1 Y4", "R10 R1", "R5", 1, id="leader-wins"),
        pytest.param("R10 J1 Y4", "R3 B13", "R5", 2, id="trump-in-the-middle-wins"),
        pytest.param("R10 J1 Y4", "R3 R1", "W1", 0, id="wizard-wins"),
    ],
)
def test_last_card_of_a_trick_credits_the_winner_who_leads_next(
    seat_1_hand: str, trick: str, card: str, winner: int
) -> None:
    # Seat 1 led, so seat 0 plays the trick's last card.
    seat_0_hand = "R5 B2 W1 G7"
    before = play_state((seat_0_hand, seat_1_hand, "G12 B11 Y13"), trick=trick)
    assert before.to_act == 0
    after = apply(before, PlayCard(parse_card(card)))
    won = [0, 0, 0]
    won[winner] = 1
    assert after == dataclasses.replace(
        before,
        hands=(
            tuple(c for c in cards(seat_0_hand) if c != parse_card(card)),
            cards(seat_1_hand),
            cards("G12 B11 Y13"),
        ),
        current_trick=Trick(leader=winner, cards=()),
        trick_history=(Trick(leader=1, cards=cards(f"{trick} {card}")),),
        tricks_won=tuple(won),
        to_act=winner,
    )
    validate_state(after)


# --------------------------------------------------------------- apply: a hand-checked round
def test_hand_checked_round_card_by_card() -> None:
    state = play_state(ROUND_HANDS)
    for seat, legal, card in ROUND_PLAYS:
        assert state.to_act == seat, card
        assert legal_actions(state) == plays(legal), card
        state = apply(state, PlayCard(parse_card(card)))
        validate_state(state)


def test_hand_checked_round_after_each_trick() -> None:
    state = play_state(ROUND_HANDS)
    won = [0, 0, 0]
    # Every trick but the last, which ends the round.
    for number, winner in enumerate(ROUND_WINNERS[:-1]):
        for _, _, card in ROUND_PLAYS[3 * number : 3 * number + 3]:
            state = apply(state, PlayCard(parse_card(card)))
        won[winner] += 1
        assert state.trick_history == ROUND_TRICKS[: number + 1]
        assert state.tricks_won == tuple(won)
        assert state.current_trick == Trick(leader=winner, cards=())
        assert state.to_act == winner


def test_hand_checked_round_is_scored_and_round_5_dealt() -> None:
    state = play_state(ROUND_HANDS)
    for _, _, card in ROUND_PLAYS:
        state = apply(state, PlayCard(parse_card(card)))
    assert state == round_5_start()
    assert state.round_number == 5
    assert state.dealer == 1  # Seat 0 dealt round 4.
    assert state.round_scores == (*round_history(3), ROUND_POINTS)
    assert state.scores == tuple(
        before + points
        for before, points in zip(play_state(ROUND_HANDS).scores, ROUND_POINTS, strict=True)
    )
    validate_state(state)


def test_one_card_round_is_scored_and_round_2_dealt() -> None:
    state = play_state(ONE_CARD_HANDS)
    assert state.round_number == 1
    assert state.round_scores == ()
    for card in ("R10", "B11", "W1"):  # Seats 1, 2 and 0.
        state = apply(state, PlayCard(parse_card(card)))
    # The Wizard wins: seat 0 makes its bid of 1, seat 1 its bid of 0, and
    # seat 2 misses its bid of 1.
    assert state == start_round(3, 0, 2, ((30, 20, -10),))
    assert state.scores == (30, 20, -10)
    assert state.dealer == 1
    validate_state(state)


# --------------------------------------------------------------- apply: random rounds
@given(round_starts(), st.randoms(use_true_random=False))
def test_random_rounds_pass_through_valid_states(start: GameState, rng: random.Random) -> None:
    for state in play_round(start, rng):
        validate_state(state)


@given(round_starts(), st.randoms(use_true_random=False))
def test_legal_card_plays_are_the_legal_plays_in_id_order(
    start: GameState, rng: random.Random
) -> None:
    for state in play_round(start, rng)[:-1]:
        if state.phase != Phase.PLAY:
            continue
        assert state.to_act is not None
        assert state.current_trick is not None
        hand = state.hands[state.to_act]
        expected = sorted(legal_plays(hand, state.current_trick.cards))
        assert legal_actions(state) == tuple(PlayCard(card) for card in expected)


@given(round_starts(), st.randoms(use_true_random=False))
def test_seats_play_in_turn_from_their_own_hands(start: GameState, rng: random.Random) -> None:
    states = play_round(start, rng)
    n = start.num_players
    # The round's last card deals a new round, so it is checked separately.
    for before, after in itertools.pairwise(states[:-1]):
        if before.phase != Phase.PLAY:
            continue
        assert before.to_act is not None
        assert before.current_trick is not None
        trick = before.current_trick
        seat = before.to_act
        assert seat == (trick.leader + len(trick.cards)) % n
        played = set(before.hands[seat]) - set(after.hands[seat])
        assert len(played) == 1
        assert len(after.hands[seat]) == len(before.hands[seat]) - 1
        for other in range(n):
            if other != seat:
                assert after.hands[other] == before.hands[other]


@given(round_starts(), st.randoms(use_true_random=False))
def test_a_round_plays_one_trick_per_card_in_hand(start: GameState, rng: random.Random) -> None:
    states = play_round(start, rng)
    last = states[-2]  # Just before the round's last card.
    n, r = start.num_players, start.round_number
    card_plays = sum(s.phase == Phase.PLAY for s in states[:-1])
    assert card_plays == n * r
    assert last.phase == Phase.PLAY
    assert sorted(len(hand) for hand in last.hands) == [0] * (n - 1) + [1]
    assert len(last.trick_history) == r - 1
    assert sum(last.tricks_won) == r - 1
    assert all(len(trick.cards) == n for trick in last.trick_history)
    assert last.current_trick is not None
    assert len(last.current_trick.cards) == n - 1
    tricks = (*last.trick_history, last_trick(last))
    dealt = sorted(card for hand in start.hands for card in hand)
    assert sorted(card for trick in tricks for card in trick.cards) == dealt


@given(round_starts(), st.randoms(use_true_random=False))
def test_each_trick_winner_leads_the_next_trick(start: GameState, rng: random.Random) -> None:
    last = play_round(start, rng)[-2]
    assert last.current_trick is not None
    leaders = [*(trick.leader for trick in last.trick_history), last.current_trick.leader]
    winners = [trick_winner(t.cards, t.leader, last.trump) for t in last.trick_history]
    assert leaders[0] == first_player(start.num_players, start.round_number)
    assert leaders[1:] == winners
    assert list(last.tricks_won) == [winners.count(seat) for seat in range(start.num_players)]


@given(round_starts(), st.randoms(use_true_random=False))
def test_card_play_changes_nothing_but_hands_tricks_and_turn(
    start: GameState, rng: random.Random
) -> None:
    states = play_round(start, rng)
    play_start = next(s for s in states if s.phase == Phase.PLAY)
    for name in UNCHANGED_BY_PLAY:
        assert getattr(states[-2], name) == getattr(play_start, name), name


# --------------------------------------------------------------- apply: round rollover
@given(round_starts(), st.randoms(use_true_random=False))
def test_round_end_scores_the_round_and_deals_the_next(
    start: GameState, rng: random.Random
) -> None:
    n, r = start.num_players, start.round_number
    assume(r < num_rounds(n))
    *_, before, after = play_round(start, rng)
    points = round_points(before)
    assert after == start_round(n, start.seed, r + 1, (*start.round_scores, points))


@given(round_starts(), st.randoms(use_true_random=False))
def test_round_end_appends_the_round_points_and_adds_them_up(
    start: GameState, rng: random.Random
) -> None:
    *_, before, after = play_round(start, rng)
    points = round_points(before)
    assert after.round_scores == (*before.round_scores, points)
    assert after.scores == tuple(
        total + gained for total, gained in zip(before.scores, points, strict=True)
    )


@given(round_starts(), st.randoms(use_true_random=False))
def test_round_end_moves_the_dealer_to_the_left(start: GameState, rng: random.Random) -> None:
    n = start.num_players
    assume(start.round_number < num_rounds(n))
    after = play_round(start, rng)[-1]
    assert after.round_number == start.round_number + 1
    assert after.dealer == (start.dealer + 1) % n


@given(round_starts(), st.randoms(use_true_random=False))
def test_next_round_deal_does_not_depend_on_play(start: GameState, rng: random.Random) -> None:
    n, r = start.num_players, start.round_number
    assume(r < num_rounds(n))
    after = play_round(start, rng)[-1]
    fresh = start_round(n, start.seed, r + 1, zero_history(n, r + 1))
    assert after.hands == fresh.hands
    assert after.turned_up == fresh.turned_up
    assert after.undealt == fresh.undealt


@given(final_round_starts(), st.randoms(use_true_random=False))
def test_final_round_end_finishes_the_game(start: GameState, rng: random.Random) -> None:
    *_, before, after = play_round(start, rng)
    trick = last_trick(before)
    won = list(before.tricks_won)
    won[trick_winner(trick.cards, trick.leader, before.trump)] += 1
    points = round_points(before)
    assert after == dataclasses.replace(
        before,
        phase=Phase.FINISHED,
        hands=((),) * start.num_players,
        current_trick=None,
        trick_history=(*before.trick_history, trick),
        tricks_won=tuple(won),
        scores=tuple(total + gained for total, gained in zip(before.scores, points, strict=True)),
        round_scores=(*before.round_scores, points),
        to_act=None,
    )
    validate_state(after)
    assert legal_actions(after) == ()


# --------------------------------------------------------------- apply: illegal actions
@pytest.mark.parametrize(
    ("state", "action"),
    [
        pytest.param(choose_trump_state(), PlaceBid(0), id="bid-during-trump-choice"),
        pytest.param(choose_trump_state(), PlayCard(2), id="card-during-trump-choice"),
        pytest.param(bid_state(), ChooseTrump(Suit.RED), id="trump-during-bidding"),
        pytest.param(bid_state(wizard_deck()), ChooseTrump(Suit.RED), id="trump-chosen-twice"),
        pytest.param(bid_state(), PlayCard(0), id="card-during-bidding"),
        pytest.param(bid_state(), PlaceBid(3), id="bid-above-round"),
        pytest.param(bid_state(), PlaceBid(MAX_BID), id="bid-max-in-small-round"),
        pytest.param(bid_state(), PlaceBid(-1), id="bid-negative"),
        pytest.param(finished_state(), PlaceBid(0), id="bid-when-finished"),
        pytest.param(finished_state(), ChooseTrump(Suit.RED), id="trump-when-finished"),
        pytest.param(finished_state(), PlayCard(0), id="card-when-finished"),
        pytest.param(play_state(ROUND_HANDS), PlaceBid(1), id="bid-during-play"),
        pytest.param(play_state(ROUND_HANDS), ChooseTrump(Suit.RED), id="trump-during-play"),
        pytest.param(
            play_state(ROUND_HANDS), PlayCard(parse_card("R5")), id="card-from-another-hand"
        ),
        pytest.param(play_state(ROUND_HANDS), PlayCard(parse_card("B9")), id="turned-up-card"),
        pytest.param(play_state(ROUND_HANDS), PlayCard(parse_card("G1")), id="undealt-card"),
        pytest.param(
            play_state(("R5 B2 W1 G7", "R10 J1 Y4", "G12 B11 R1 Y13"), trick="R3"),
            PlayCard(parse_card("B11")),
            id="not-following-suit",
        ),
    ],
)
def test_illegal_actions_are_rejected(state: GameState, action: Action) -> None:
    with pytest.raises(ValueError, match="not legal"):
        apply(state, action)


@pytest.mark.parametrize(
    ("state", "action", "phase"),
    [
        pytest.param(choose_trump_state(), PlaceBid(0), "CHOOSE_TRUMP", id="trump-choice"),
        pytest.param(bid_state(), ChooseTrump(Suit.RED), "BID", id="bidding"),
        pytest.param(play_state(ROUND_HANDS), PlaceBid(1), "PLAY", id="play"),
        pytest.param(finished_state(), PlaceBid(0), "FINISHED", id="finished"),
    ],
)
def test_illegal_action_error_names_action_and_phase(
    state: GameState, action: Action, phase: str
) -> None:
    with pytest.raises(ValueError, match=phase) as info:
        apply(state, action)
    assert repr(action) in str(info.value)


@given(round_starts(), st.randoms(use_true_random=False), st.integers(1, 20))
def test_bids_above_the_round_are_rejected_throughout(
    start: GameState, rng: random.Random, excess: int
) -> None:
    for state in play_to_bidding_end(start, rng)[:-1]:
        if state.phase == Phase.BID:
            with pytest.raises(ValueError, match="not legal"):
                apply(state, PlaceBid(state.round_number + excess))


def test_rejected_action_does_not_change_state() -> None:
    state = bid_state()
    with pytest.raises(ValueError, match="not legal"):
        apply(state, PlaceBid(3))
    assert state == bid_state()


# --------------------------------------------------------------- is_terminal and returns
@pytest.mark.parametrize(
    "state",
    [
        pytest.param(new_game(3, 0), id="new-game"),
        pytest.param(choose_trump_state(), id="trump-choice"),
        pytest.param(bid_state(), id="bidding"),
        pytest.param(play_state(ROUND_HANDS), id="play"),
        pytest.param(round_5_start(), id="next-round"),
        pytest.param(start_round(3, 0, 20, zero_history(3, 20)), id="final-round"),
    ],
)
def test_game_in_progress_is_not_terminal(state: GameState) -> None:
    assert not is_terminal(state)


def test_finished_game_is_terminal() -> None:
    assert is_terminal(finished_state())


def test_returns_are_the_final_scores() -> None:
    state = finished_state()
    assert returns(state) == totals(FINISHED_ROUND_SCORES)
    assert returns(state) == state.scores


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(new_game(3, 0), id="new-game"),
        pytest.param(bid_state(), id="bidding"),
        pytest.param(play_state(ROUND_HANDS), id="play"),
        pytest.param(start_round(3, 0, 20, zero_history(3, 20)), id="final-round"),
    ],
)
def test_returns_before_the_end_raises(state: GameState) -> None:
    with pytest.raises(ValueError, match="not finished"):
        returns(state)


def test_is_terminal_and_returns_do_not_change_state() -> None:
    state = finished_state()
    is_terminal(state)
    returns(state)
    assert state == finished_state()


# --------------------------------------------------------------- full games
FULL_GAMES = [
    pytest.param(players, seed, id=f"{players}-players-seed-{seed}")
    for players in PLAYER_COUNTS
    for seed in (0, 1)
]


@pytest.mark.parametrize(("players", "seed"), FULL_GAMES)
def test_full_game_passes_through_valid_states(players: int, seed: int) -> None:
    for state in play_game(players, seed, seed):
        validate_state(state)


@pytest.mark.parametrize(("players", "seed"), FULL_GAMES)
def test_full_game_is_terminal_only_at_the_end(players: int, seed: int) -> None:
    game = play_game(players, seed, seed)
    assert [is_terminal(state) for state in game] == [False] * (len(game) - 1) + [True]
    assert all(legal_actions(state) for state in game[:-1])
    end = game[-1]
    assert end.phase == Phase.FINISHED
    assert end.round_number == num_rounds(players)
    assert legal_actions(end) == ()


@pytest.mark.parametrize(("players", "seed"), FULL_GAMES)
def test_full_game_plays_every_round_in_order(players: int, seed: int) -> None:
    game = play_game(players, seed, seed)
    rounds = [state.round_number for state in game]
    assert rounds == sorted(rounds)
    assert sorted(set(rounds)) == list(range(1, num_rounds(players) + 1))
    card_plays = sum(state.phase == Phase.PLAY for state in game)
    assert card_plays == sum(players * r for r in range(1, num_rounds(players) + 1))


@pytest.mark.parametrize(("players", "seed"), FULL_GAMES)
def test_full_game_deals_each_round_from_the_seed(players: int, seed: int) -> None:
    for r, first in first_state_of_each_round(play_game(players, seed, seed)).items():
        assert first == start_round(players, seed, r, first.round_scores)
        assert first.dealer == dealer(players, r)


@pytest.mark.parametrize(("players", "seed"), FULL_GAMES)
def test_full_game_records_each_round_score(players: int, seed: int) -> None:
    game = play_game(players, seed, seed)
    ends = [
        (before, after)
        for before, after in itertools.pairwise(game)
        if after.round_number != before.round_number or after.phase == Phase.FINISHED
    ]
    assert len(ends) == num_rounds(players)
    for number, (before, after) in enumerate(ends, start=1):
        assert len(after.round_scores) == number
        assert after.round_scores[-1] == round_points(before)


@pytest.mark.parametrize(("players", "seed"), FULL_GAMES)
def test_full_game_returns_add_up_the_round_scores(players: int, seed: int) -> None:
    end = play_game(players, seed, seed)[-1]
    assert len(end.round_scores) == num_rounds(players)
    assert returns(end) == end.scores == totals(end.round_scores, players)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_earlier_play_does_not_change_later_deals(players: int) -> None:
    seed = 7
    first, second = play_game(players, seed, 0), play_game(players, seed, 1)
    assert first != second  # The two games are played differently...
    deals = [
        {r: (s.hands, s.turned_up, s.undealt) for r, s in first_state_of_each_round(game).items()}
        for game in (first, second)
    ]
    assert deals[0] == deals[1]  # ...but every round is dealt the same.


@pytest.mark.parametrize(("players", "seed"), FULL_GAMES)
def test_same_seed_and_play_give_the_same_game(players: int, seed: int) -> None:
    play_game.cache_clear()
    first = play_game(players, seed, seed)
    play_game.cache_clear()
    assert play_game(players, seed, seed) == first
