"""Unit tests for alphaansage.cli.

The rendering tests build information states by hand, so each snapshot
reads like the table a player would see. render_table never reads the trick
history or the round scores, so the hand-built states leave out past tricks
and fill round_scores with placeholder rows.

The game-loop tests play whole seeded games through play_game with a
ScriptedPlayer, which answers every prompt and gives wrong answers first, so
re-prompting is exercised all through a game.
"""

import itertools
import random
import re
from collections.abc import Sequence
from importlib.metadata import entry_points

import pytest
from hypothesis import given
from hypothesis import strategies as st

from alphaansage import cli
from alphaansage.cli import (
    parse_action,
    play_game,
    prompt_action,
    render_round_summary,
    render_standings,
    render_table,
    render_trick_result,
    sorted_hand,
)
from alphaansage.game.actions import (
    Action,
    ChooseTrump,
    PlaceBid,
    PlayCard,
    apply,
)
from alphaansage.game.cards import DECK, Suit, card_str, is_wizard, parse_card
from alphaansage.game.playout import random_playout
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, dealer, num_rounds
from alphaansage.game.state import (
    InformationState,
    Phase,
    Trick,
    information_state,
    new_game,
    start_round,
)

CARD_TOKEN = re.compile(r"\b[RBGYWJ]\d{1,2}\b")


def cards(text: str) -> tuple[int, ...]:
    """Return the card IDs for space-separated card strings, such as "R7 W2"."""
    return tuple(parse_card(word) for word in text.split())


def view(
    *,
    seat: int,
    num_players: int,
    round_number: int,
    phase: Phase,
    hand: str,
    turned_up: str | None,
    trump: Suit | None,
    bids: tuple[int | None, ...],
    tricks_won: tuple[int, ...],
    scores: tuple[int, ...],
    to_act: int | None,
    current_trick: Trick | None = None,
) -> InformationState:
    """Return a hand-built information state; see the module docstring."""
    scored = round_number if phase == Phase.FINISHED else round_number - 1
    rows = (scores,) + ((0,) * num_players,) * (scored - 1) if scored else ()
    return InformationState(
        seat=seat,
        num_players=num_players,
        round_number=round_number,
        dealer=dealer(num_players, round_number),
        phase=phase,
        hand=cards(hand),
        turned_up=None if turned_up is None else parse_card(turned_up),
        trump=trump,
        bids=bids,
        current_trick=current_trick,
        trick_history=(),
        tricks_won=tricks_won,
        scores=scores,
        round_scores=rows,
        to_act=to_act,
    )


def lines(*text: str) -> str:
    """Join lines with newlines, so a snapshot can be written one line per argument."""
    return "\n".join(text)


# ------------------------------------------------------------ hand sorting
def test_sorted_hand_puts_jesters_first_then_suits_then_wizards() -> None:
    hand = cards("W3 Y1 R13 J2 B5 R2 J1 G7 W1 B12")
    assert sorted_hand(hand) == cards("J1 J2 R2 R13 B5 B12 G7 Y1 W1 W3")


def test_sorted_hand_of_the_whole_deck() -> None:
    suited = [f"{letter}{rank}" for letter in "RBGY" for rank in range(1, 14)]
    expected = cards(" ".join(["J1", "J2", "J3", "J4", *suited, "W1", "W2", "W3", "W4"]))
    assert sorted_hand(DECK) == expected


@given(st.permutations(DECK).map(lambda deck: deck[:20]))
def test_sorted_hand_ignores_the_order_it_is_given(hand: Sequence[int]) -> None:
    assert sorted_hand(hand) == sorted_hand(sorted(hand))
    assert sorted(sorted_hand(hand)) == sorted(hand)


def test_sorted_hand_of_an_empty_hand() -> None:
    assert sorted_hand(()) == ()


# ------------------------------------------------------- table snapshots
def test_table_while_the_dealer_chooses_trump() -> None:
    info = view(
        seat=1,
        num_players=3,
        round_number=2,
        phase=Phase.CHOOSE_TRUMP,
        hand="B5 J3",
        turned_up="W2",
        trump=None,
        bids=(None, None, None),
        tricks_won=(0, 0, 0),
        scores=(20, -10, 30),
        to_act=1,
    )
    assert render_table(info) == lines(
        "Round 2 of 20 | Dealer: seat 1 | Turned up: W2 | Trump: dealer to choose",
        "",
        "  Seat     Bid  Won  Score",
        "  0          -    0     20",
        "> 1 (you)    -    0    -10",
        "  2          -    0     30",
        "",
        "Your hand: J3 B5",
        "Your turn to choose trump.",
    )


def test_table_during_bidding() -> None:
    info = view(
        seat=0,
        num_players=4,
        round_number=3,
        phase=Phase.BID,
        hand="W3 G13 R2",
        turned_up="R7",
        trump=Suit.RED,
        bids=(0, None, None, 1),
        tricks_won=(0, 0, 0, 0),
        scores=(30, -10, 20, 0),
        to_act=1,
    )
    assert render_table(info) == lines(
        "Round 3 of 15 | Dealer: seat 2 | Turned up: R7 | Trump: Red",
        "",
        "  Seat     Bid  Won  Score",
        "  0 (you)    0    0     30",
        "> 1          -    0    -10",
        "  2          -    0     20",
        "  3          1    0      0",
        "",
        "Your hand: R2 G13 W3",
        "Waiting for seat 1 to bid.",
    )


def test_table_in_the_middle_of_a_trick() -> None:
    info = view(
        seat=2,
        num_players=3,
        round_number=3,
        phase=Phase.PLAY,
        hand="Y4 J1",
        turned_up="J2",
        trump=None,
        bids=(1, 0, 2),
        tricks_won=(1, 0, 0),
        scores=(0, 30, -20),
        to_act=2,
        current_trick=Trick(leader=0, cards=cards("B3 W1")),
    )
    assert render_table(info) == lines(
        "Round 3 of 20 | Dealer: seat 2 | Turned up: J2 | Trump: none",
        "",
        "  Seat     Bid  Won  Score",
        "  0          1    1      0",
        "  1          0    0     30",
        "> 2 (you)    2    0    -20",
        "",
        "Trick: B3 (seat 0), W1 (seat 1)",
        "Your hand: J1 Y4",
        "Your turn to play.",
    )


def test_table_before_a_trick_is_led() -> None:
    info = view(
        seat=0,
        num_players=3,
        round_number=1,
        phase=Phase.PLAY,
        hand="Y12",
        turned_up="G9",
        trump=Suit.GREEN,
        bids=(0, 1, 0),
        tricks_won=(0, 0, 0),
        scores=(0, 0, 0),
        to_act=1,
        current_trick=Trick(leader=1, cards=()),
    )
    assert render_table(info) == lines(
        "Round 1 of 20 | Dealer: seat 0 | Turned up: G9 | Trump: Green",
        "",
        "  Seat     Bid  Won  Score",
        "  0 (you)    0    0      0",
        "> 1          1    0      0",
        "  2          0    0      0",
        "",
        "Trick: no cards yet",
        "Your hand: Y12",
        "Waiting for seat 1 to play.",
    )


def test_table_once_the_game_is_finished() -> None:
    info = view(
        seat=2,
        num_players=3,
        round_number=20,
        phase=Phase.FINISHED,
        hand="",
        turned_up=None,
        trump=None,
        bids=(5, 7, 8),
        tricks_won=(5, 6, 9),
        scores=(210, 150, -40),
        to_act=None,
    )
    assert render_table(info) == lines(
        "Round 20 of 20 | Dealer: seat 1 | Turned up: none | Trump: none",
        "",
        "  Seat     Bid  Won  Score",
        "  0          5    5    210",
        "  1          7    6    150",
        "  2 (you)    8    9    -40",
        "",
        "Your hand: empty",
        "Game over.",
    )


# ------------------------------------------------------- table details
@pytest.mark.parametrize(
    ("phase", "turned_up", "trump", "expected"),
    [
        pytest.param(Phase.BID, "R7", Suit.RED, "Turned up: R7 | Trump: Red", id="suited"),
        pytest.param(Phase.BID, "Y1", Suit.YELLOW, "Turned up: Y1 | Trump: Yellow", id="yellow"),
        pytest.param(Phase.BID, "J2", None, "Turned up: J2 | Trump: none", id="jester"),
        pytest.param(
            Phase.CHOOSE_TRUMP,
            "W4",
            None,
            "Turned up: W4 | Trump: dealer to choose",
            id="wizard-choosing",
        ),
        pytest.param(Phase.BID, "W4", Suit.BLUE, "Turned up: W4 | Trump: Blue", id="wizard-chosen"),
    ],
)
def test_header_shows_the_turned_up_card_and_trump(
    phase: Phase, turned_up: str, trump: Suit | None, expected: str
) -> None:
    info = view(
        seat=0,
        num_players=3,
        round_number=2,
        phase=phase,
        hand="R1 R2",
        turned_up=turned_up,
        trump=trump,
        bids=(None, None, None),
        tricks_won=(0, 0, 0),
        scores=(0, 0, 0),
        to_act=1 if phase == Phase.CHOOSE_TRUMP else 2,
    )
    header = render_table(info).splitlines()[0]
    assert header.endswith(expected)


def test_trick_names_who_played_each_card() -> None:
    info = view(
        seat=1,
        num_players=4,
        round_number=2,
        phase=Phase.PLAY,
        hand="G2",
        turned_up="B9",
        trump=Suit.BLUE,
        bids=(1, 1, 0, 0),
        tricks_won=(0, 0, 0, 0),
        scores=(0, 0, 0, 0),
        to_act=0,
        current_trick=Trick(leader=2, cards=cards("R5 R11")),
    )
    rendered = render_table(info).splitlines()
    assert "Trick: R5 (seat 2), R11 (seat 3)" in rendered
    assert "Waiting for seat 0 to play." in rendered


def test_trick_cards_wrap_round_the_table() -> None:
    info = view(
        seat=3,
        num_players=4,
        round_number=2,
        phase=Phase.PLAY,
        hand="G2",
        turned_up="B9",
        trump=Suit.BLUE,
        bids=(1, 0, 0, 0),
        tricks_won=(0, 0, 0, 0),
        scores=(0, 0, 0, 0),
        to_act=1,
        current_trick=Trick(leader=2, cards=cards("R5 J4 B1")),
    )
    assert "Trick: R5 (seat 2), J4 (you), B1 (seat 0)" in render_table(info).splitlines()


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("players", range(MIN_PLAYERS, MAX_PLAYERS + 1))
def test_table_shows_no_hidden_card(players: int, seed: int) -> None:
    """Every card shown is the seat's own, in the current trick, or turned up."""
    playout = random_playout(players, seed, record_actions=True)
    assert playout.actions is not None
    state = new_game(players, seed)
    for action in (*playout.actions, None):
        for seat in range(players):
            info = information_state(state, seat)
            visible = set(info.hand)
            if info.current_trick is not None:
                visible.update(info.current_trick.cards)
            if info.turned_up is not None:
                visible.add(info.turned_up)
            shown = {parse_card(token) for token in CARD_TOKEN.findall(render_table(info))}
            assert shown <= visible
            assert set(info.hand) <= shown
        if action is not None:
            state = apply(state, action)


# ------------------------------------------------------------ trick results
@pytest.mark.parametrize(
    ("trick", "trump", "you", "expected"),
    [
        pytest.param(
            Trick(leader=0, cards=cards("B3 W1 Y4")),
            None,
            2,
            "Seat 1 wins the trick: B3 (seat 0), W1 (seat 1), Y4 (you)",
            id="wizard-wins",
        ),
        pytest.param(
            Trick(leader=1, cards=cards("R5 R11 Y2")),
            Suit.YELLOW,
            0,
            "You win the trick: R5 (seat 1), R11 (seat 2), Y2 (you)",
            id="trump-wins",
        ),
        pytest.param(
            Trick(leader=2, cards=cards("G8 G3 G13 B1")),
            Suit.RED,
            1,
            "Seat 0 wins the trick: G8 (seat 2), G3 (seat 3), G13 (seat 0), B1 (you)",
            id="highest-of-led-suit",
        ),
        pytest.param(
            Trick(leader=1, cards=cards("J1 J2 J3")),
            None,
            1,
            "You win the trick: J1 (you), J2 (seat 2), J3 (seat 0)",
            id="all-jesters",
        ),
    ],
)
def test_render_trick_result(trick: Trick, trump: Suit | None, you: int, expected: str) -> None:
    assert render_trick_result(trick, trump, len(trick.cards), you) == expected


# ------------------------------------------------------------ round summary
def test_render_round_summary() -> None:
    assert render_round_summary(
        3,
        bids=(1, 0, 2),
        tricks_won=(1, 1, 1),
        points=(30, -10, -10),
        totals=(30, 20, -20),
        you=1,
    ) == lines(
        "Round 3 results",
        "  Seat     Bid  Won  Points  Total",
        "  0          1    1      30     30",
        "  1 (you)    0    1     -10     20",
        "  2          2    1     -10    -20",
    )


# ------------------------------------------------------------ standings
def test_render_standings_ranks_by_score_and_shares_tied_places() -> None:
    assert render_standings((10, 70, 70), you=1) == lines(
        "Final standings",
        "  1. seat 1 (you)    70",
        "  1. seat 2          70",
        "  3. seat 0          10",
    )


def test_render_standings_with_negative_scores() -> None:
    assert render_standings((-30, 40, -120, 0), you=3) == lines(
        "Final standings",
        "  1. seat 1          40",
        "  2. seat 3 (you)     0",
        "  3. seat 0         -30",
        "  4. seat 2        -120",
    )


# ------------------------------------------------------------ parsing input
@pytest.mark.parametrize(
    ("text", "phase", "expected"),
    [
        ("red", Phase.CHOOSE_TRUMP, ChooseTrump(Suit.RED)),
        ("  Blue ", Phase.CHOOSE_TRUMP, ChooseTrump(Suit.BLUE)),
        ("G", Phase.CHOOSE_TRUMP, ChooseTrump(Suit.GREEN)),
        ("y", Phase.CHOOSE_TRUMP, ChooseTrump(Suit.YELLOW)),
        ("YELLOW", Phase.CHOOSE_TRUMP, ChooseTrump(Suit.YELLOW)),
        ("0", Phase.BID, PlaceBid(0)),
        (" 12 ", Phase.BID, PlaceBid(12)),
        ("R7", Phase.PLAY, PlayCard(parse_card("R7"))),
        ("r7", Phase.PLAY, PlayCard(parse_card("R7"))),
        (" w2\n", Phase.PLAY, PlayCard(parse_card("W2"))),
        ("j4", Phase.PLAY, PlayCard(parse_card("J4"))),
        ("Y13", Phase.PLAY, PlayCard(parse_card("Y13"))),
    ],
)
def test_parse_action(text: str, phase: Phase, expected: Action) -> None:
    assert parse_action(text, phase) == expected


@pytest.mark.parametrize(
    ("text", "phase"),
    [
        ("", Phase.CHOOSE_TRUMP),
        ("purple", Phase.CHOOSE_TRUMP),
        ("re", Phase.CHOOSE_TRUMP),
        ("2", Phase.CHOOSE_TRUMP),
        ("", Phase.BID),
        ("two", Phase.BID),
        ("-1", Phase.BID),
        ("1.5", Phase.BID),
        ("R7", Phase.BID),
        ("", Phase.PLAY),
        ("R14", Phase.PLAY),
        ("W5", Phase.PLAY),
        ("X3", Phase.PLAY),
        ("7", Phase.PLAY),
        ("red", Phase.PLAY),
        ("R7", Phase.FINISHED),
    ],
)
def test_parse_action_rejects(text: str, phase: Phase) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - any message will do
        parse_action(text, phase)


# ------------------------------------------------------------ prompting
class Script:
    """A reader that answers prompts from a fixed list, recording each prompt."""

    def __init__(self, *answers: str) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


BIDDING = view(
    seat=0,
    num_players=3,
    round_number=2,
    phase=Phase.BID,
    hand="R1 W1",
    turned_up="B4",
    trump=Suit.BLUE,
    bids=(None, None, 1),
    tricks_won=(0, 0, 0),
    scores=(0, 0, 0),
    to_act=0,
)
BIDS = (PlaceBid(0), PlaceBid(1), PlaceBid(2))

CHOOSING = view(
    seat=1,
    num_players=3,
    round_number=2,
    phase=Phase.CHOOSE_TRUMP,
    hand="R1 W1",
    turned_up="W2",
    trump=None,
    bids=(None, None, None),
    tricks_won=(0, 0, 0),
    scores=(0, 0, 0),
    to_act=1,
)
TRUMPS = tuple(ChooseTrump(suit) for suit in Suit)

PLAYING = view(
    seat=0,
    num_players=3,
    round_number=4,
    phase=Phase.PLAY,
    hand="W3 B5 R9 R2",
    turned_up="G1",
    trump=Suit.GREEN,
    bids=(0, 1, 1),
    tricks_won=(0, 0, 0),
    scores=(0, 0, 0),
    to_act=0,
    current_trick=Trick(leader=1, cards=cards("R4 R6")),
)
PLAYS = tuple(PlayCard(card) for card in cards("R2 R9 W3"))


def test_prompt_for_a_bid() -> None:
    read, written = Script("1"), list[str]()
    assert prompt_action(BIDDING, BIDS, read, written.append) == PlaceBid(1)
    assert read.prompts == ["Your bid (0-2): "]
    assert written == []


def test_prompt_for_trump() -> None:
    read, written = Script("green"), list[str]()
    assert prompt_action(CHOOSING, TRUMPS, read, written.append) == ChooseTrump(Suit.GREEN)
    assert read.prompts == ["Choose trump (red, blue, green, yellow): "]
    assert written == []


def test_prompt_for_a_card_lists_the_legal_cards_in_hand_order() -> None:
    read, written = Script("r9"), list[str]()
    assert prompt_action(PLAYING, PLAYS, read, written.append) == PlayCard(parse_card("R9"))
    assert read.prompts == ["Your card (R2, R9, W3): "]
    assert written == []


@pytest.mark.parametrize(
    ("info", "legal", "answers", "expected"),
    [
        pytest.param(BIDDING, BIDS, ["", "lots", "-1", "3", "2"], PlaceBid(2), id="bid"),
        pytest.param(CHOOSING, TRUMPS, ["purple", "7", "b"], ChooseTrump(Suit.BLUE), id="trump"),
        pytest.param(
            PLAYING,
            PLAYS,
            ["B5", "G7", "R99", "w3"],
            PlayCard(parse_card("W3")),
            id="card",
        ),
    ],
)
def test_prompt_asks_again_after_invalid_or_illegal_input(
    info: InformationState, legal: Sequence[Action], answers: list[str], expected: Action
) -> None:
    read, written = Script(*answers), list[str]()
    assert prompt_action(info, legal, read, written.append) == expected
    assert len(read.prompts) == len(answers)
    assert len(set(read.prompts)) == 1
    assert len(written) == len(answers) - 1
    assert all(message.strip() for message in written)


def test_prompt_passes_on_the_end_of_input() -> None:
    with pytest.raises(EOFError):
        prompt_action(BIDDING, BIDS, Script("nope"), list[str]().append)


def test_prompt_refuses_a_finished_game() -> None:
    finished = view(
        seat=0,
        num_players=3,
        round_number=20,
        phase=Phase.FINISHED,
        hand="",
        turned_up=None,
        trump=None,
        bids=(0, 0, 0),
        tricks_won=(0, 0, 20),
        scores=(0, 0, 0),
        to_act=None,
    )
    with pytest.raises(ValueError, match="FINISHED"):
        prompt_action(finished, (), Script("0"), list[str]().append)


def test_prompt_refuses_when_it_is_not_the_players_turn() -> None:
    other = view(
        seat=1,
        num_players=3,
        round_number=2,
        phase=Phase.BID,
        hand="R1 W1",
        turned_up="B4",
        trump=Suit.BLUE,
        bids=(None, None, 1),
        tricks_won=(0, 0, 0),
        scores=(0, 0, 0),
        to_act=0,
    )
    read = Script("0")
    with pytest.raises(ValueError, match="turn"):
        prompt_action(other, BIDS, read, list[str]().append)
    assert read.prompts == []


# ------------------------------------------------------------ the game loop
class ScriptedPlayer:
    """A reader that answers every prompt of a game, trying wrong answers first.

    Trump: "purple" (invalid), then "red". Bids: "lots" (invalid), "99"
    (illegal), then "0", which is always legal. Cards: every card string in
    deck order, round and round, so each prompt is answered by the first
    legal card the cycle comes to, after any number of illegal ones.
    """

    def __init__(self) -> None:
        self.prompts: list[str] = []
        self._trump = itertools.cycle(["purple", "red"])
        self._bid = itertools.cycle(["lots", "99", "0"])
        self._card = itertools.cycle(["X9", *(card_str(card) for card in DECK)])

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if prompt.startswith("Choose trump"):
            return next(self._trump)
        if prompt.startswith("Your bid"):
            return next(self._bid)
        assert prompt.startswith("Your card"), prompt
        return next(self._card)


def human_trump_choices(players: int, seat: int, seed: int) -> int:
    """Return how many rounds the seat deals with a Wizard turned up."""
    count = 0
    for r in range(1, num_rounds(players) + 1):
        if dealer(players, r) != seat:
            continue
        turned_up = start_round(players, seed, r, ((0,) * players,) * (r - 1)).turned_up
        count += turned_up is not None and is_wizard(turned_up)
    return count


def total_tricks(players: int) -> int:
    """Return the number of tricks in a whole game."""
    return sum(range(1, num_rounds(players) + 1))


# Each of these has the human deal a round with a Wizard turned up.
GAMES = [
    pytest.param(3, 0, 3, id="3-players-seat-0"),
    pytest.param(4, 2, 0, id="4-players-seat-2"),
    pytest.param(6, 5, 2, id="6-players-seat-5"),
]


def run(players: int, seat: int, seed: int) -> tuple[tuple[int, ...], ScriptedPlayer, list[str]]:
    """Play a game with a fresh ScriptedPlayer; return the scores, the reader and the output."""
    read, written = ScriptedPlayer(), list[str]()
    scores = play_game(players, seat, seed, read=read, write=written.append)
    return scores, read, written


@pytest.mark.parametrize(("players", "seat", "seed"), GAMES)
def test_scripted_game_plays_to_the_end(players: int, seat: int, seed: int) -> None:
    scores, _, written = run(players, seat, seed)
    assert len(scores) == players
    assert all(score % 10 == 0 for score in scores)
    assert written[-1] == render_standings(scores, seat)
    assert written[-2].endswith("Game over.")


@pytest.mark.parametrize(("players", "seat", "seed"), GAMES)
def test_scripted_game_prompts_the_human_once_per_decision(
    players: int, seat: int, seed: int
) -> None:
    _, read, written = run(players, seat, seed)
    trump_choices = human_trump_choices(players, seat, seed)
    assert trump_choices > 0  # The cases are chosen so the trump prompt is reached.
    accepted_bids = sum(prompt.startswith("Your bid") for prompt in read.prompts) // 3
    assert accepted_bids == num_rounds(players)
    assert sum(prompt.startswith("Choose trump") for prompt in read.prompts) == 2 * trump_choices
    decisions = trump_choices + num_rounds(players) + total_tricks(players)
    tables = [block for block in written if "\nYour hand: " in block]
    assert len(tables) == decisions + 1  # One before each decision, and the final table.


@pytest.mark.parametrize(("players", "seat", "seed"), GAMES)
def test_scripted_game_reports_every_trick_round_and_opponent_action(
    players: int, seat: int, seed: int
) -> None:
    _, _, written = run(players, seat, seed)
    output = "\n".join(written)
    tricks = re.findall(r"^(?:Seat \d+ wins|You win) the trick: ", output, re.MULTILINE)
    assert len(tricks) == total_tricks(players)
    titles = re.findall(r"^Round (\d+) results$", output, re.MULTILINE)
    assert titles == [str(r) for r in range(1, num_rounds(players) + 1)]
    others = players - 1
    bids = re.findall(r"^Seat (\d+) bids \d+\.$", output, re.MULTILINE)
    assert len(bids) == others * num_rounds(players)
    plays = re.findall(r"^Seat (\d+) plays [RBGYWJ]\d+\.$", output, re.MULTILINE)
    assert len(plays) == others * total_tricks(players)
    assert str(seat) not in set(bids) | set(plays)
    assert output.count("Final standings") == 1


@pytest.mark.parametrize(("players", "seat", "seed"), GAMES)
def test_same_seed_and_input_give_the_same_game(players: int, seat: int, seed: int) -> None:
    assert run(players, seat, seed)[::2] == run(players, seat, seed)[::2]


def test_different_seeds_give_different_games() -> None:
    assert run(4, 0, 0)[2] != run(4, 0, 1)[2]


def test_game_does_not_use_the_global_random_state() -> None:
    random.seed(1)
    first = run(3, 1, 4)
    random.seed(2)
    assert run(3, 1, 4)[::2] == first[::2]


def test_game_does_not_change_the_global_random_state() -> None:
    random.seed(3)
    before = random.getstate()
    run(3, 1, 4)
    assert random.getstate() == before


@pytest.mark.parametrize(
    ("players", "seat"),
    [(MIN_PLAYERS - 1, 0), (MAX_PLAYERS + 1, 0), (3, 3), (4, -1), (6, 6)],
)
def test_game_refuses_an_invalid_player_count_or_seat(players: int, seat: int) -> None:
    read = ScriptedPlayer()
    with pytest.raises(ValueError):  # noqa: PT011 - any message will do
        play_game(players, seat, 0, read=read, write=list[str]().append)
    assert read.prompts == []


def test_game_passes_on_the_end_of_input() -> None:
    with pytest.raises(EOFError):
        play_game(3, 0, 0, read=Script(), write=list[str]().append)


# ------------------------------------------------------------ main
def test_main_plays_a_game_with_the_given_options(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    read = ScriptedPlayer()
    monkeypatch.setattr("builtins.input", read)
    assert cli.main(["--players", "3", "--seat", "2", "--seed", "7"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0] == "Seed: 7"
    assert "Round 20 results" in out
    assert "Final standings" in out
    assert "  2 (you)" in out


def test_main_short_options(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("builtins.input", ScriptedPlayer())
    assert cli.main(["-p", "5", "-s", "4", "--seed", "1"]) == 0
    out = capsys.readouterr().out
    assert "Round 12 results" in out
    assert "  4 (you)" in out


def test_main_defaults_to_four_players_seat_0_and_a_random_seed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("builtins.input", ScriptedPlayer())
    monkeypatch.setattr("sys.argv", ["alphaansage"])
    assert cli.main() == 0
    out = capsys.readouterr().out
    assert re.fullmatch(r"Seed: -?\d+", out.splitlines()[0])
    assert f"Round 1 of {num_rounds(cli.DEFAULT_PLAYERS)} " in out
    assert "  0 (you)" in out


def test_main_same_seed_gives_the_same_game(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs = []
    for _ in range(2):
        monkeypatch.setattr("builtins.input", ScriptedPlayer())
        assert cli.main(["--seed", "11"]) == 0
        outputs.append(capsys.readouterr().out)
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize(
    "argv",
    [
        ["--players", "2"],
        ["--players", "7"],
        ["--players", "four"],
        ["--players", "3", "--seat", "3"],
        ["--seat", "-1"],
        ["--seed", "abc"],
        ["--colour", "red"],
    ],
)
def test_main_rejects_invalid_options(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    read = ScriptedPlayer()
    monkeypatch.setattr("builtins.input", read)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)
    assert exit_info.value.code == 2
    assert capsys.readouterr().err
    assert read.prompts == []


def test_main_returns_1_when_the_input_runs_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("builtins.input", Script())
    assert cli.main(["--seed", "0"]) == 1


def test_main_returns_130_on_ctrl_c(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(prompt: str) -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)
    assert cli.main(["--seed", "0"]) == 130


def test_console_script_runs_main() -> None:
    (script,) = entry_points(group="console_scripts", name="alphaansage")
    assert script.load() is cli.main
