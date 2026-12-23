"""Unit tests for alphaansage.game.state.

The hand-built states use 3 players in round 2, dealt from the unshuffled
deck: seat 1 deals, seat 2 bids and leads first, the hands are
((1, 4), (2, 5), (0, 3)) and R6 is turned up, so red is trump.
"""

import dataclasses
import random
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage.game.cards import DECK, NUM_CARDS, Suit, is_wizard, parse_card
from alphaansage.game.dealing import deal, trump_suit
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, dealer, first_player, num_rounds
from alphaansage.game.state import (
    GameState,
    InformationState,
    Phase,
    Trick,
    information_state,
    new_game,
    start_round,
    validate_state,
)

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))
BAD_PLAYER_COUNTS = [-1, 0, 1, 2, 7, 10]

valid_players = st.integers(MIN_PLAYERS, MAX_PLAYERS)
seeds = st.integers(0, 2**32 - 1)

WIZARD = parse_card("W1")


def dealt_state(deck: tuple[int, ...] = DECK, **changes: Any) -> GameState:
    """Return a valid BID state for 3 players in round 2, then apply changes.

    Seat 2 has bid 1 and seat 0 is to act. With a Wizard turned up, trump is
    set to blue, as if the dealer had chosen it.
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
        bids=(None, None, 1),
        current_trick=None,
        trick_history=(),
        tricks_won=(0, 0, 0),
        scores=(0, 0, 0),
        to_act=0,
    )
    return dataclasses.replace(state, **changes)


def wizard_deck() -> tuple[int, ...]:
    """Return a full deck that turns up a Wizard for 3 players in round 2."""
    deck = [card for card in DECK if card != WIZARD]
    deck.insert(6, WIZARD)
    return tuple(deck)


def choose_trump_state(**changes: Any) -> GameState:
    """Return a valid CHOOSE_TRUMP state, then apply changes."""
    state = dealt_state(
        wizard_deck(), phase=Phase.CHOOSE_TRUMP, trump=None, bids=(None, None, None), to_act=1
    )
    return dataclasses.replace(state, **changes)


def play_state(**changes: Any) -> GameState:
    """Return a valid PLAY state, then apply changes.

    Every seat has bid, seat 2 has led J1 to the first trick, and seat 0 is
    to act.
    """
    state = dealt_state(
        phase=Phase.PLAY,
        hands=((1, 4), (2, 5), (3,)),
        bids=(1, 0, 2),
        current_trick=Trick(leader=2, cards=(0,)),
        to_act=0,
    )
    return dataclasses.replace(state, **changes)


def finished_state(**changes: Any) -> GameState:
    """Return a valid FINISHED state for 3 players, then apply changes.

    Every card has been played in the final round's 20 tricks.
    """
    state = GameState(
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
        scores=(150, 70, -30),
        to_act=None,
    )
    return dataclasses.replace(state, **changes)


def all_cards(state: GameState) -> list[int]:
    """Return every card in a new game: the hands, turned-up and undealt cards."""
    cards = [card for hand in state.hands for card in hand]
    cards.extend(state.undealt)
    if state.turned_up is not None:
        cards.append(state.turned_up)
    return cards


# --------------------------------------------------------------- new_game: validity
@given(valid_players, seeds)
def test_new_game_is_valid(players: int, seed: int) -> None:
    validate_state(new_game(players, seed))


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_new_game_is_valid_at_every_player_count(players: int) -> None:
    for seed in range(20):
        validate_state(new_game(players, seed))


@pytest.mark.parametrize("players", BAD_PLAYER_COUNTS)
def test_new_game_rejects_bad_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="player"):
        new_game(players, 0)


# --------------------------------------------------------------- new_game: fields
@given(valid_players, seeds)
def test_new_game_starts_round_one(players: int, seed: int) -> None:
    state = new_game(players, seed)
    assert state.seed == seed
    assert state.num_players == players
    assert state.round_number == 1
    assert state.dealer == 0


@given(valid_players, seeds)
def test_new_game_deals_one_card_to_each_seat(players: int, seed: int) -> None:
    state = new_game(players, seed)
    assert len(state.hands) == players
    assert all(len(hand) == 1 for hand in state.hands)


@given(valid_players, seeds)
def test_new_game_holds_every_card_once(players: int, seed: int) -> None:
    state = new_game(players, seed)
    assert state.turned_up is not None
    assert sorted(all_cards(state)) == list(DECK)
    assert len(state.undealt) == NUM_CARDS - players - 1


@given(valid_players, seeds)
def test_new_game_has_no_bids_tricks_or_points(players: int, seed: int) -> None:
    state = new_game(players, seed)
    assert state.bids == (None,) * players
    assert state.current_trick is None
    assert state.trick_history == ()
    assert state.tricks_won == (0,) * players
    assert state.scores == (0,) * players


@given(valid_players, seeds)
def test_new_game_phase_follows_the_turned_up_card(players: int, seed: int) -> None:
    state = new_game(players, seed)
    assert state.turned_up is not None
    if is_wizard(state.turned_up):
        assert state.phase == Phase.CHOOSE_TRUMP
        assert state.trump is None
        assert state.to_act == 0
    else:
        assert state.phase == Phase.BID
        assert state.trump == trump_suit(state.turned_up)
        assert state.to_act == 1


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_new_game_can_start_in_either_phase(players: int) -> None:
    phases = {new_game(players, seed).phase for seed in range(2000)}
    assert phases == {Phase.CHOOSE_TRUMP, Phase.BID}


# --------------------------------------------------------------- new_game: seeding
@given(valid_players, seeds)
def test_same_seed_gives_same_game(players: int, seed: int) -> None:
    assert new_game(players, seed) == new_game(players, seed)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_different_seeds_give_different_deals(players: int) -> None:
    games = [new_game(players, seed) for seed in range(20)]
    assert len({(game.hands, game.undealt) for game in games}) > 1


def test_new_game_ignores_the_global_random_state() -> None:
    random.seed(1)
    first = new_game(4, 123)
    random.seed(2)
    second = new_game(4, 123)
    assert first == second


@pytest.mark.parametrize("seed", [-1, -(2**40), 2**64])
def test_new_game_accepts_any_int_seed(seed: int) -> None:
    validate_state(new_game(4, seed))


# --------------------------------------------------------------- immutability
def test_state_is_frozen() -> None:
    state = dealt_state()
    with pytest.raises(dataclasses.FrozenInstanceError):
        state.to_act = 1  # type: ignore[misc]


def test_trick_is_frozen() -> None:
    trick = Trick(leader=0, cards=(1, 2))
    with pytest.raises(dataclasses.FrozenInstanceError):
        trick.leader = 1  # type: ignore[misc]


@given(valid_players, seeds)
def test_new_game_uses_tuples_throughout(players: int, seed: int) -> None:
    state = new_game(players, seed)
    for field in (state.hands, state.undealt, state.bids, state.trick_history):
        assert isinstance(field, tuple)
    assert all(isinstance(hand, tuple) for hand in state.hands)
    assert isinstance(state.tricks_won, tuple)
    assert isinstance(state.scores, tuple)


def test_equal_states_hash_equally() -> None:
    assert hash(play_state()) == hash(play_state())
    assert len({play_state(), play_state(), dealt_state()}) == 2


# --------------------------------------------------------------- validate_state: valid states
@pytest.mark.parametrize(
    "state",
    [
        pytest.param(dealt_state(), id="bid"),
        pytest.param(dealt_state(bids=(None, None, None), to_act=2), id="bid-none-yet"),
        pytest.param(dealt_state(bids=(0, None, 2), to_act=1), id="bid-dealer-last"),
        pytest.param(choose_trump_state(), id="choose-trump"),
        pytest.param(play_state(), id="play"),
        pytest.param(finished_state(), id="finished"),
    ],
)
def test_valid_states_pass(state: GameState) -> None:
    validate_state(state)


@pytest.mark.parametrize("suit", list(Suit))
def test_any_chosen_suit_is_valid_after_a_wizard(suit: Suit) -> None:
    validate_state(dealt_state(wizard_deck(), trump=suit))


# --------------------------------------------------------------- validate_state: broken states
@pytest.mark.parametrize(
    "state",
    [
        # Players, round and dealer.
        pytest.param(dealt_state(num_players=2), id="too-few-players"),
        pytest.param(dealt_state(num_players=7), id="too-many-players"),
        pytest.param(dealt_state(round_number=0), id="round-zero"),
        pytest.param(dealt_state(round_number=num_rounds(3) + 1), id="round-past-last"),
        pytest.param(dealt_state(dealer=0), id="wrong-dealer"),
        # One entry per seat.
        pytest.param(dealt_state(hands=((1, 4), (2, 5))), id="hands-short"),
        pytest.param(dealt_state(bids=(None, 1)), id="bids-short"),
        pytest.param(dealt_state(tricks_won=(0, 0, 0, 0)), id="tricks-won-long"),
        pytest.param(dealt_state(scores=(0, 0)), id="scores-short"),
        # Every card exactly once.
        pytest.param(dealt_state(undealt=DECK[8:]), id="card-missing"),
        pytest.param(dealt_state(undealt=DECK[6:]), id="card-twice"),
        pytest.param(dealt_state(undealt=(*DECK[7:], NUM_CARDS)), id="card-too-high"),
        pytest.param(dealt_state(undealt=(-1, *DECK[8:])), id="card-negative"),
        # Who acts.
        pytest.param(dealt_state(to_act=None), id="no-one-to-act"),
        pytest.param(dealt_state(to_act=3), id="to-act-not-a-seat"),
        pytest.param(finished_state(to_act=0), id="finished-someone-to-act"),
        # Bids and tricks.
        pytest.param(play_state(bids=(3, 0, 2)), id="bid-too-high"),
        pytest.param(play_state(bids=(-1, 0, 2)), id="bid-negative"),
        pytest.param(play_state(tricks_won=(1, 0, 0)), id="tricks-won-not-played"),
        # CHOOSE_TRUMP.
        pytest.param(
            dealt_state(phase=Phase.CHOOSE_TRUMP, trump=None, bids=(None,) * 3, to_act=1),
            id="choose-without-wizard",
        ),
        pytest.param(choose_trump_state(trump=Suit.RED), id="choose-trump-already-set"),
        pytest.param(choose_trump_state(bids=(None, None, 1), to_act=1), id="choose-after-a-bid"),
        pytest.param(choose_trump_state(to_act=2), id="choose-not-dealer"),
        # BID.
        pytest.param(dealt_state(trump=Suit.BLUE), id="bid-wrong-trump"),
        pytest.param(dealt_state(trump=None), id="bid-trump-missing"),
        pytest.param(dealt_state(wizard_deck(), trump=None), id="bid-wizard-trump-unchosen"),
        pytest.param(dealt_state(bids=(None, 1, None), to_act=0), id="bid-out-of-order"),
        pytest.param(dealt_state(to_act=1), id="bid-wrong-seat"),
        pytest.param(dealt_state(bids=(0, 1, 2), to_act=2), id="bid-everyone-has-bid"),
        pytest.param(dealt_state(current_trick=Trick(leader=2, cards=())), id="bid-trick-started"),
        pytest.param(
            dealt_state(hands=((1,), (2, 5), (0, 3)), undealt=(4, *DECK[7:])),
            id="bid-hand-short",
        ),
        pytest.param(
            dealt_state(
                hands=((1, 4), (2, 5), (3,)),
                current_trick=None,
                trick_history=(Trick(leader=2, cards=(0,)),),
            ),
            id="bid-trick-in-history",
        ),
        # PLAY.
        pytest.param(play_state(bids=(1, None, 2)), id="play-bid-missing"),
        pytest.param(play_state(trump=Suit.GREEN), id="play-wrong-trump"),
        pytest.param(
            play_state(hands=((1, 4), (2, 5), (0, 3)), current_trick=None),
            id="play-no-current-trick",
        ),
    ],
)
def test_broken_states_are_rejected(state: GameState) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - each case breaks a different invariant
        validate_state(state)


# --------------------------------------------------------------- information_state
PUBLIC_FIELDS = (
    "num_players",
    "round_number",
    "dealer",
    "phase",
    "turned_up",
    "trump",
    "bids",
    "current_trick",
    "trick_history",
    "tricks_won",
    "scores",
    "to_act",
)


def shuffle_hidden(state: GameState, seat: int, rng: random.Random) -> GameState:
    """Return the state with the cards hidden from seat dealt out afresh.

    The other seats' hands and the undealt cards are pooled, shuffled and
    dealt back so every hand keeps its size. The seed is changed too, since
    it is hidden as well. Everything seat can see stays the same.
    """
    others = [s for s in range(state.num_players) if s != seat]
    pool = [card for s in others for card in state.hands[s]]
    pool.extend(state.undealt)
    rng.shuffle(pool)
    hands = list(state.hands)
    for s in others:
        size = len(hands[s])
        hands[s], pool = tuple(pool[:size]), pool[size:]
    return dataclasses.replace(state, seed=state.seed + 1, hands=tuple(hands), undealt=tuple(pool))


@pytest.mark.parametrize(
    "state",
    [
        pytest.param(dealt_state(), id="bid"),
        pytest.param(choose_trump_state(), id="choose-trump"),
        pytest.param(play_state(), id="play"),
        pytest.param(finished_state(), id="finished"),
    ],
)
def test_information_state_copies_public_fields(state: GameState) -> None:
    for seat in range(state.num_players):
        info = information_state(state, seat)
        assert info.seat == seat
        assert info.hand == state.hands[seat]
        for name in PUBLIC_FIELDS:
            assert getattr(info, name) == getattr(state, name), name


def test_information_state_has_no_hidden_fields() -> None:
    names = {field.name for field in dataclasses.fields(InformationState)}
    assert names == {"seat", "hand", *PUBLIC_FIELDS}


@given(valid_players, seeds, st.randoms(use_true_random=False))
def test_hidden_cards_do_not_change_information_state(
    players: int, seed: int, rng: random.Random
) -> None:
    state = new_game(players, seed)
    for seat in range(players):
        other = shuffle_hidden(state, seat, rng)
        validate_state(other)
        assert information_state(other, seat) == information_state(state, seat)


@pytest.mark.parametrize("seed", range(10))
def test_hidden_cards_do_not_change_information_state_in_play(seed: int) -> None:
    state = play_state()
    for seat in range(state.num_players):
        other = shuffle_hidden(state, seat, random.Random(seed))
        validate_state(other)
        assert information_state(other, seat) == information_state(state, seat)


def test_own_hand_changes_information_state() -> None:
    state = dealt_state()
    swapped = dealt_state(hands=((2, 5), (1, 4), (0, 3)))
    assert information_state(swapped, 0) != information_state(state, 0)


def test_seats_get_different_information_states() -> None:
    state = play_state()
    views = {information_state(state, seat) for seat in range(state.num_players)}
    assert len(views) == state.num_players


@pytest.mark.parametrize("seat", [-1, 3, 4])
def test_information_state_rejects_bad_seat(seat: int) -> None:
    with pytest.raises(ValueError, match="seat"):
        information_state(dealt_state(), seat)


def test_information_state_does_not_change_state() -> None:
    state = play_state()
    information_state(state, 0)
    assert state == play_state()


def test_information_state_is_frozen_and_hashable() -> None:
    info = information_state(play_state(), 0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        info.seat = 1  # type: ignore[misc]
    assert hash(info) == hash(information_state(play_state(), 0))


@given(valid_players, seeds)
def test_information_state_uses_tuples(players: int, seed: int) -> None:
    info = information_state(new_game(players, seed), 0)
    for field in (info.hand, info.bids, info.trick_history, info.tricks_won, info.scores):
        assert isinstance(field, tuple)


@st.composite
def round_starts(draw: st.DrawFn) -> GameState:
    """Draw the start of any round of any game, with arbitrary earlier scores."""
    players = draw(valid_players)
    round_number = draw(st.integers(1, num_rounds(players)))
    scores = draw(st.lists(st.integers(-500, 500), min_size=players, max_size=players))
    return start_round(players, draw(seeds), round_number, tuple(scores))


# --------------------------------------------------------------- start_round
@given(valid_players, seeds)
def test_start_round_one_matches_new_game(players: int, seed: int) -> None:
    assert start_round(players, seed, 1, (0,) * players) == new_game(players, seed)


@given(round_starts())
def test_start_round_is_valid(state: GameState) -> None:
    validate_state(state)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_start_round_is_valid_in_every_round(players: int) -> None:
    for round_number in range(1, num_rounds(players) + 1):
        for seed in range(5):
            validate_state(start_round(players, seed, round_number, (0,) * players))


@given(round_starts())
def test_start_round_deals_a_fresh_round(state: GameState) -> None:
    n, r = state.num_players, state.round_number
    assert state.dealer == dealer(n, r)
    assert all(len(hand) == r for hand in state.hands)
    assert state.bids == (None,) * n
    assert state.current_trick is None
    assert state.trick_history == ()
    assert state.tricks_won == (0,) * n


@given(valid_players, seeds, st.data())
def test_start_round_carries_the_scores(players: int, seed: int, data: st.DataObject) -> None:
    scores = tuple(data.draw(st.lists(st.integers(-500, 500), min_size=players, max_size=players)))
    round_number = data.draw(st.integers(1, num_rounds(players)))
    assert start_round(players, seed, round_number, scores).scores == scores


@given(round_starts())
def test_start_round_phase_follows_the_turned_up_card(state: GameState) -> None:
    n, r = state.num_players, state.round_number
    if state.turned_up is not None and is_wizard(state.turned_up):
        assert state.phase == Phase.CHOOSE_TRUMP
        assert state.trump is None
        assert state.to_act == dealer(n, r)
    else:
        assert state.phase == Phase.BID
        assert state.trump == trump_suit(state.turned_up)
        assert state.to_act == first_player(n, r)


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_final_round_turns_up_nothing_and_has_no_trump(players: int) -> None:
    for seed in range(10):
        state = start_round(players, seed, num_rounds(players), (0,) * players)
        assert state.turned_up is None
        assert state.undealt == ()
        assert state.trump is None
        assert state.phase == Phase.BID


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_rounds_can_start_in_either_phase(players: int) -> None:
    round_number = 2
    zeros = (0,) * players
    phases = {start_round(players, seed, round_number, zeros).phase for seed in range(2000)}
    assert phases == {Phase.CHOOSE_TRUMP, Phase.BID}


@given(valid_players, seeds, st.data())
def test_deal_depends_only_on_seed_and_round(players: int, seed: int, data: st.DataObject) -> None:
    round_number = data.draw(st.integers(1, num_rounds(players)))
    first = start_round(players, seed, round_number, (0,) * players)
    second = start_round(players, seed, round_number, (100,) * players)
    assert first.hands == second.hands
    assert first.undealt == second.undealt
    assert first.turned_up == second.turned_up


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_rounds_of_one_game_are_dealt_differently(players: int) -> None:
    zeros = (0,) * players
    deals = {start_round(players, 7, r, zeros).undealt for r in range(1, num_rounds(players))}
    assert len(deals) == num_rounds(players) - 1


def test_start_round_ignores_the_global_random_state() -> None:
    random.seed(1)
    first = start_round(4, 123, 5, (0,) * 4)
    random.seed(2)
    second = start_round(4, 123, 5, (0,) * 4)
    assert first == second


@pytest.mark.parametrize("players", [-1, 0, 2, 7])
def test_start_round_rejects_bad_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="player"):
        start_round(players, 0, 1, (0,) * max(players, 0))


@pytest.mark.parametrize("round_number", [-1, 0, num_rounds(4) + 1])
def test_start_round_rejects_bad_round(round_number: int) -> None:
    with pytest.raises(ValueError, match="round"):
        start_round(4, 0, round_number, (0,) * 4)


@pytest.mark.parametrize("scores", [(), (0, 0, 0), (0, 0, 0, 0, 0)])
def test_start_round_rejects_scores_not_one_per_seat(scores: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="scores"):
        start_round(4, 0, 1, scores)
