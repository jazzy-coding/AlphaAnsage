"""Module for playing Wizard in the terminal against random opponents.

The rendering functions turn what a player may see into text. render_table
takes an InformationState, never a GameState, so a rendering cannot show
another seat's hand or the undealt cards. The other render_* functions take
only public results: a completed trick, a round's scores, the final scores.

play_game runs a whole game with one human seat. Every other seat takes a
uniformly random legal action until the Phase 2 agents exist. Input and
output go through the read and write callables, so tests can script a game;
main wires them to input and print and is the console script's entry point:

    alphaansage --players 4 --seat 0 --seed 7

Seats are numbered from 0, as everywhere else in the engine. Cards are
written as cards.card_str writes them (R7, W2, J4), and the player types them
the same way, in either case.

Tables are fixed-width. In render_table each seat row is the marker (">" for
the seat to act, otherwise blank) padded to 2 characters, the seat label
padded to 9 (the seat number, followed by " (you)" for the player's own
seat), then the bid ("-" if not made yet) right-aligned in 3, tricks won in
5 and score in 7. render_round_summary uses the same seat column, with bid in
3, won in 5, points in 8 and total in 7.
"""

from collections.abc import Callable, Sequence

from alphaansage.game.actions import Action
from alphaansage.game.cards import Suit
from alphaansage.game.state import InformationState, Phase, Trick

DEFAULT_PLAYERS: int = 4
"""The player count when --players is not given."""

type Reader = Callable[[str], str]
"""Show a prompt and return the line the player typed, like input."""

type Writer = Callable[[str], None]
"""Show one block of text, like print."""


def sorted_hand(hand: Sequence[int]) -> tuple[int, ...]:
    """Return a hand in the order it is shown to the player.

    Jesters come first (J1 to J4), then the suited cards grouped by suit in
    Suit order (red, blue, green, yellow) and ascending rank within a suit,
    then the Wizards (W1 to W4).

    Args:
        hand: Card IDs. It is not changed.

    Returns:
        The same cards, sorted.
    """
    raise NotImplementedError


def render_table(info: InformationState) -> str:
    """Return the table as one player sees it, as lines joined by newlines.

    The lines are, in order:

    - A header: "Round {r} of {num_rounds} | Dealer: seat {d} | Turned up:
      {card} | Trump: {suit}". The turned-up card is "none" in the final
      round. Trump is the suit name ("Red"), "none" if there is no trump,
      or "dealer to choose" in the CHOOSE_TRUMP phase.
    - A blank line, then a column header and one row per seat in seat order,
      with each seat's bid, tricks won this round and total score; see the
      module docstring for the widths.
    - A blank line.
    - In the PLAY phase only, the current trick: "Trick: " and each card
      played so far with who played it, as "B3 (seat 0), W1 (you)", or
      "Trick: no cards yet".
    - "Your hand: " and the hand in sorted_hand order, separated by spaces,
      or "Your hand: empty".
    - Whose turn it is: "Your turn to choose trump.", "Your turn to bid." or
      "Your turn to play." for the player's own seat, "Waiting for seat {s}
      to choose trump.", "... to bid." or "... to play." for another seat,
      and "Game over." once the game is FINISHED.

    Only the given information state is read, so the other hands and the
    undealt cards cannot appear.

    Args:
        info: What the player can see. info.seat is the player's seat.

    Returns:
        The rendered table, with no trailing newline.
    """
    raise NotImplementedError


def render_trick_result(trick: Trick, trump: Suit | None, num_players: int, you: int) -> str:
    """Return one line naming a completed trick's winner and its cards.

    For example "Seat 1 wins the trick: B3 (seat 0), W1 (seat 1), Y4 (you)",
    or "You win the trick: ..." when the player won it. The cards are listed
    in the order they were played. The winner is tricks.trick_winner's.

    Args:
        trick: A completed trick, with one card per seat.
        trump: The round's trump suit, or None for no trump.
        num_players: The number of players.
        you: The player's seat.

    Returns:
        The line, with no trailing newline.
    """
    raise NotImplementedError


def render_round_summary(
    round_number: int,
    bids: Sequence[int],
    tricks_won: Sequence[int],
    points: Sequence[int],
    totals: Sequence[int],
    you: int,
) -> str:
    """Return a round's results: a title line, a column header, one row per seat.

    The title is "Round {round_number} results". Each row gives the seat's
    bid, tricks won, points scored this round and total score after it; see
    the module docstring for the widths.

    Args:
        round_number: The round that has just been scored.
        bids: Each seat's bid, indexed by seat.
        tricks_won: The tricks each seat won, indexed by seat.
        points: What each seat scored this round, indexed by seat.
        totals: Each seat's total score after this round, indexed by seat.
        you: The player's seat.

    Returns:
        The summary, with no trailing newline.
    """
    raise NotImplementedError


def render_standings(scores: Sequence[int], you: int) -> str:
    """Return the final standings, highest score first.

    The first line is "Final standings". Each seat then gets a line: its
    place right-aligned in 3 characters, ". ", its label ("seat 2", or
    "seat 1 (you)") padded to 12, and its score right-aligned in 6. Tied
    seats share a place and are listed in seat order; the place after a tie
    skips, so two seats tied first are followed by a third.

    Args:
        scores: Each seat's final score, indexed by seat.
        you: The player's seat.

    Returns:
        The standings, with no trailing newline.
    """
    raise NotImplementedError


def parse_action(text: str, phase: Phase) -> Action:
    """Return the action a player's typed line stands for.

    Surrounding whitespace is ignored, and so is letter case.

    - CHOOSE_TRUMP: a suit name or its first letter ("red", "R") gives a
      ChooseTrump.
    - BID: a whole number of tricks ("2") gives a PlaceBid. Its legality is
      not checked here.
    - PLAY: a card string ("r7", "W2") gives a PlayCard. Whether the card is
      held or may be played is not checked here.

    Args:
        text: The line the player typed.
        phase: The phase the game is in.

    Returns:
        The action.

    Raises:
        ValueError: If the text does not name an action of the phase's
            kind, or the phase is FINISHED.
    """
    raise NotImplementedError


def prompt_action(
    info: InformationState, legal: Sequence[Action], read: Reader, write: Writer
) -> Action:
    """Ask the player for an action until they give a legal one.

    The prompt depends on the phase:

    - CHOOSE_TRUMP: "Choose trump (red, blue, green, yellow): "
    - BID: "Your bid (0-{round_number}): "
    - PLAY: "Your card ({legal cards}): ", the legal cards separated by ", "
      in sorted_hand order.

    A line parse_action rejects, or an action not in legal, makes the
    function write one line saying what was wrong and ask again with the
    same prompt.

    Args:
        info: What the player can see. info.seat must be the seat to act.
        legal: The legal actions, as actions.legal_actions gives them.
        read: Shows a prompt and returns the typed line.
        write: Shows a message.

    Returns:
        The first legal action the player gives.

    Raises:
        ValueError: If info is in the FINISHED phase or it is not info.seat's
            turn.
        EOFError: Passed on from read, when the input runs out.
    """
    raise NotImplementedError


def play_game(
    num_players: int,
    human_seat: int,
    seed: int,
    *,
    read: Reader = input,
    write: Writer = print,
) -> tuple[int, ...]:
    """Play a whole game with one human seat, and return the final scores.

    The game is state.new_game(num_players, seed). The human acts at
    human_seat through prompt_action. Every other seat plays
    rng.choice(legal_actions(state)), where rng is random.Random(seed),
    created once for the game, so the same seed and the same typed lines
    always give the same game.

    Output, in order of events:

    - Before each of the human's decisions, render_table of the human's
      information state.
    - After each other seat's action, one line: "Seat 2 chooses Red as
      trump.", "Seat 2 bids 1." or "Seat 2 plays R7."
    - After each trick, render_trick_result.
    - After each round, render_round_summary.
    - At the end, render_table of the finished game and render_standings.

    Args:
        num_players: The number of players, from MIN_PLAYERS to MAX_PLAYERS.
        human_seat: The human's seat, from 0 to num_players - 1.
        seed: The seed for the deals and the other seats' choices.
        read: Shows a prompt and returns the typed line.
        write: Shows a block of text.

    Returns:
        Each seat's final score, indexed by seat.

    Raises:
        ValueError: If the player count or the seat is out of range.
        EOFError: Passed on from read, when the input runs out.
    """
    raise NotImplementedError


def main(argv: Sequence[str] | None = None) -> int:
    """Run the console script: parse the options and play one game.

    Options:

    - --players, -p: the number of players, from MIN_PLAYERS to
      MAX_PLAYERS (default DEFAULT_PLAYERS).
    - --seat, -s: the human's seat, from 0 to players - 1 (default 0).
    - --seed: the game seed (default: a random one).

    "Seed: {seed}" is printed first, so any game can be replayed. The game
    then runs through play_game with input and print.

    Args:
        argv: The arguments, without the program name. None means
            sys.argv[1:].

    Returns:
        The exit code: 0 once the game is finished, 1 if the input runs out
        first, and 130 if the player presses Ctrl+C.

    Raises:
        SystemExit: With code 2, from argparse, for invalid options,
            including a seat outside the player count.
    """
    raise NotImplementedError
