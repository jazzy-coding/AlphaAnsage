"""Unit tests for alphaansage.game.fast.

The reference engine says what is correct: the compiled rules, deals and
steps are compared with it. CI also runs this file with NUMBA_DISABLE_JIT=1,
so that coverage can see inside the functions.
"""

import random

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from alphaansage.game import scoring, tricks
from alphaansage.game.actions import (
    NUM_ACTIONS,
    PlaceBid,
    PlayCard,
    apply,
    encode_action,
    is_terminal,
    legal_actions,
)
from alphaansage.game.arrays import NONE, StateArrays, from_game_states, to_game_state
from alphaansage.game.cards import DECK, Suit, parse_card
from alphaansage.game.fast import (
    led_suit,
    legal_mask,
    legal_plays,
    new_games,
    random_action,
    random_playouts,
    round_score,
    step,
    trick_winner,
)
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, num_rounds
from alphaansage.game.state import GameState, Phase, new_game, start_round, validate_state

# Without the JIT, NumPy warns when the shuffle's 64-bit arithmetic wraps, as it should.
pytestmark = pytest.mark.filterwarnings("ignore:overflow encountered in scalar:RuntimeWarning")

PLAYER_COUNTS = list(range(MIN_PLAYERS, MAX_PLAYERS + 1))
SEEDS = st.integers(-(2**63), 2**63 - 1)
TRUMPS = [None, *Suit]


def cards(text: str) -> list[int]:
    """Return the card IDs of a space-separated list, such as "R7 W1"."""
    return [parse_card(card) for card in text.split()]


def to_mask(hand: list[int] | tuple[int, ...]) -> int:
    """Return a hand as a bitmask."""
    return sum(1 << card for card in hand)


def suit_id(suit: Suit | None) -> int:
    """Return a suit as the arrays store it."""
    return NONE if suit is None else suit.value


def mask_ids(arrays: StateArrays, game: int) -> list[int]:
    """Return the action IDs in a game's legal mask."""
    out = np.ones(NUM_ACTIONS, np.bool_)  # Stale entries must be cleared.
    legal_mask(arrays, game, out)
    return [int(i) for i in np.flatnonzero(out)]


def reference_ids(state: GameState) -> list[int]:
    """Return the action IDs the reference engine allows."""
    return [encode_action(action) for action in legal_actions(state)]


def state_in(phase: Phase, players: int = 3) -> GameState:
    """Return a state in a phase; in PLAY, one where a suit must be followed."""
    for seed in range(100):
        rng = random.Random(seed)
        state = new_game(players, seed)
        while True:
            if state.phase == phase:
                if phase != Phase.PLAY:
                    return state
                assert state.to_act is not None
                if len(legal_actions(state)) < len(state.hands[state.to_act]):
                    return state
            if is_terminal(state):
                break
            state = apply(state, rng.choice(legal_actions(state)))
    raise AssertionError(f"No game reached {phase}.")


# --------------------------------------------------------------- rules
@pytest.mark.parametrize(
    ("trick", "expected"),
    [
        ("", None),
        ("J1", None),
        ("J1 J2 G4 R5", Suit.GREEN),
        ("W1 R5", None),
        ("J1 W4 R5", None),
        ("Y13 W1", Suit.YELLOW),
    ],
)
def test_led_suit(trick: str, expected: Suit | None) -> None:
    assert led_suit(np.array(cards(trick), np.int8)) == suit_id(expected)


@pytest.mark.parametrize(
    ("hand", "led", "expected"),
    [
        ("R1 R13 B1 W1 J1", Suit.RED, "R1 R13 W1 J1"),
        ("Y1 Y13 G13 W4 J4", Suit.YELLOW, "Y1 Y13 W4 J4"),
        ("B1 B2 W1 J1", Suit.RED, "B1 B2 W1 J1"),
        ("W1 W2 J1 J2", Suit.RED, "W1 W2 J1 J2"),
        ("R1 B1 J1", None, "R1 B1 J1"),
    ],
)
def test_legal_plays(hand: str, led: Suit | None, expected: str) -> None:
    assert legal_plays(to_mask(cards(hand)), suit_id(led)) == to_mask(cards(expected))


@settings(deadline=None)
@given(st.permutations(DECK), st.integers(1, 20), st.integers(0, MAX_PLAYERS - 1))
def test_legal_plays_match_the_reference(deck: list[int], held: int, played: int) -> None:
    hand, trick = deck[:held], deck[held : held + played]
    expected = to_mask(tricks.legal_plays(hand, trick))
    assert legal_plays(to_mask(hand), led_suit(np.array(trick, np.int8))) == expected


@pytest.mark.parametrize(
    ("trick", "trump", "position"),
    [
        ("R13 W2 W1", Suit.RED, 1),
        ("J3 J1 J2", None, 0),
        ("J3 J1 J2", Suit.RED, 0),
        ("R13 B1 R12", Suit.BLUE, 1),
        ("B1 B2 B13", Suit.BLUE, 2),
        ("J1 R2 Y13", None, 1),
        ("R2 Y13 R3", Suit.GREEN, 2),
    ],
)
def test_trick_winner(trick: str, trump: Suit | None, position: int) -> None:
    played = np.array(cards(trick), np.int8)
    for leader in range(3):
        assert trick_winner(played, leader, suit_id(trump)) == (leader + position) % 3


@settings(deadline=None)
@given(st.permutations(DECK), st.sampled_from(PLAYER_COUNTS), st.sampled_from(TRUMPS), st.data())
def test_trick_winner_matches_the_reference(
    deck: list[int], players: int, trump: Suit | None, data: st.DataObject
) -> None:
    trick, leader = deck[:players], data.draw(st.integers(0, players - 1))
    expected = tricks.trick_winner(trick, leader, trump)
    assert trick_winner(np.array(trick, np.int8), leader, suit_id(trump)) == expected


def test_round_score_matches_the_reference() -> None:
    for bid in range(21):
        for won in range(21):
            assert round_score(bid, won) == scoring.round_score(bid, won)


# --------------------------------------------------------------- new games
@settings(deadline=None)
@given(st.sampled_from(PLAYER_COUNTS), st.lists(SEEDS, max_size=4))
def test_new_games_match_the_reference(players: int, seeds: list[int]) -> None:
    arrays = new_games(players, seeds)
    assert len(arrays.seed) == len(seeds)
    for game, seed in enumerate(seeds):
        assert to_game_state(arrays, game) == new_game(players, seed)


@pytest.mark.parametrize("players", [-1, 0, MIN_PLAYERS - 1, MAX_PLAYERS + 1, 256 + 3])
def test_new_games_reject_an_invalid_player_count(players: int) -> None:
    with pytest.raises(ValueError, match="num_players"):
        new_games(players, [0])


@pytest.mark.parametrize("seed", [2**63, -(2**63) - 1])
def test_new_games_reject_a_seed_outside_64_signed_bits(seed: int) -> None:
    with pytest.raises(ValueError, match="64 signed bits"):
        new_games(3, [0, seed])


# --------------------------------------------------------------- steps
@pytest.mark.parametrize("players", PLAYER_COUNTS)
@pytest.mark.parametrize("seed", [0, 1, -5])
def test_a_replayed_game_matches_the_reference_at_every_step(players: int, seed: int) -> None:
    rng = random.Random(seed)
    state = new_game(players, seed)
    arrays = new_games(players, [seed])
    while not is_terminal(state):
        assert mask_ids(arrays, 0) == reference_ids(state)
        action = rng.choice(legal_actions(state))
        state = apply(state, action)
        step(arrays, 0, encode_action(action))
        assert to_game_state(arrays, 0) == state
    assert mask_ids(arrays, 0) == []


def test_replayed_games_cover_every_phase_and_trump() -> None:
    # Otherwise the replays above could miss a branch of the rules.
    seen: set[object] = set()
    for players in PLAYER_COUNTS:
        for seed in (0, 1, -5):
            rng = random.Random(seed)
            state = new_game(players, seed)
            while not is_terminal(state):
                seen |= {state.phase, state.trump}
                state = apply(state, rng.choice(legal_actions(state)))
    assert seen == {Phase.CHOOSE_TRUMP, Phase.BID, Phase.PLAY, None, *Suit}


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_every_deal_of_a_game_matches_the_reference(players: int) -> None:
    # Ends each round at once by starting from its last card.
    for r in range(1, num_rounds(players)):
        state = start_round(players, 7, r, ((0,) * players,) * (r - 1))
        while state.round_number == r:
            before, action = state, legal_actions(state)[0]
            state = apply(state, action)
        arrays = from_game_states([before])
        step(arrays, 0, encode_action(action))
        assert to_game_state(arrays, 0) == state


def test_a_step_clears_every_trace_of_the_last_round() -> None:
    # Unused entries are part of the layout, though to_game_state ignores them.
    state = start_round(3, 4, 2, ((0, 0, 0),))
    arrays = from_game_states([state])
    while state.round_number == 2:
        action = legal_actions(state)[0]
        state = apply(state, action)
        step(arrays, 0, encode_action(action))
    for name, array in from_game_states([state])._asdict().items():
        assert np.array_equal(getattr(arrays, name), array), name


def test_a_step_changes_only_its_own_game() -> None:
    states = [state_in(Phase.PLAY, n) for n in PLAYER_COUNTS]
    arrays = from_game_states(states)
    action = legal_actions(states[1])[0]
    step(arrays, 1, encode_action(action))
    states[1] = apply(states[1], action)
    assert [to_game_state(arrays, game) for game in range(len(states))] == states


@pytest.mark.parametrize("phase", list(Phase))
def test_illegal_actions_raise_and_change_nothing(phase: Phase) -> None:
    state = state_in(phase)
    arrays = from_game_states([state])
    legal = set(reference_ids(state))
    for action in {*range(-2, NUM_ACTIONS + 70), 2**40, -(2**40)} - legal:
        with pytest.raises(ValueError, match="not legal"):
            step(arrays, 0, action)
    assert to_game_state(arrays, 0) == state


@pytest.mark.parametrize("game", [-1, 2])
def test_a_game_outside_the_batch_raises(game: int) -> None:
    # Compiled code does not check indices itself, so this could corrupt memory.
    arrays = new_games(3, [0, 1])
    with pytest.raises(IndexError, match="batch"):
        step(arrays, game, 60)
    with pytest.raises(IndexError, match="batch"):
        legal_mask(arrays, game, np.zeros(NUM_ACTIONS, np.bool_))


def test_a_mask_of_the_wrong_size_raises() -> None:
    with pytest.raises(ValueError, match="one entry per action"):
        legal_mask(new_games(3, [0]), 0, np.zeros(NUM_ACTIONS - 1, np.bool_))


# --------------------------------------------------------------- playouts
@pytest.mark.parametrize("phase", [Phase.CHOOSE_TRUMP, Phase.BID, Phase.PLAY])
def test_random_action_gives_each_legal_action_equally_often(phase: Phase) -> None:
    state = state_in(phase)
    arrays = from_game_states([state])
    legal = reference_ids(state)
    picked = [random_action(arrays, 0, np.uint64(draw)) for draw in range(2 * len(legal))]
    assert sorted(picked) == sorted(2 * legal)
    assert random_action(arrays, 0, np.uint64(2**64 - 1)) in legal


@pytest.mark.parametrize("players", PLAYER_COUNTS)
def test_playouts_finish_and_their_last_round_replays(players: int) -> None:
    arrays = new_games(players, range(5))
    random_playouts(arrays, 3)
    for game in range(5):
        end = to_game_state(arrays, game)
        validate_state(end)
        assert is_terminal(end)
        assert end.seed == game

        # The final round is all still there, so the reference engine can check it.
        # Nothing is turned up in it, so it has no trump choice.
        state = start_round(players, game, num_rounds(players), end.round_scores[:-1])
        while state.phase == Phase.BID:
            assert state.to_act is not None
            bid = end.bids[state.to_act]
            assert bid is not None
            state = apply(state, PlaceBid(bid))
        for trick in end.trick_history:
            for card in trick.cards:
                state = apply(state, PlayCard(card))
        assert state == end


def test_playouts_continue_from_any_state() -> None:
    states = [state_in(phase) for phase in Phase]
    arrays = from_game_states(states)
    random_playouts(arrays, 0)
    ends = [to_game_state(arrays, game) for game in range(len(states))]
    assert all(is_terminal(end) for end in ends)
    assert ends[-1] == states[-1]  # It was finished already.
    for state, end in zip(states, ends, strict=True):
        assert end.round_scores[: len(state.round_scores)] == state.round_scores


def test_the_playout_seed_decides_the_moves() -> None:
    def ends(seed: int) -> list[GameState]:
        arrays = new_games(4, [8, 8, 9])
        random_playouts(arrays, seed)
        return [to_game_state(arrays, game) for game in range(3)]

    first = ends(1)
    assert ends(1) == first
    assert ends(-1) != first
    assert first[0] != first[1]  # Equal games in a batch are played differently.
