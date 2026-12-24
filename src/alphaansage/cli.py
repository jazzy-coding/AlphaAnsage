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

import argparse
import random
from collections.abc import Callable, Sequence

from alphaansage.game.actions import (
    Action,
    ChooseTrump,
    PlaceBid,
    PlayCard,
    apply,
    is_terminal,
    legal_actions,
    returns,
)
from alphaansage.game.cards import (
    Suit,
    card_str,
    is_jester,
    is_wizard,
    parse_card,
    rank_of,
    suit_of,
)
from alphaansage.game.rounds import MAX_PLAYERS, MIN_PLAYERS, num_rounds
from alphaansage.game.state import (
    GameState,
    InformationState,
    Phase,
    Trick,
    information_state,
    new_game,
)
from alphaansage.game.tricks import trick_winner

DEFAULT_PLAYERS: int = 4
"""The player count when --players is not given."""

type Reader = Callable[[str], str]
"""Show a prompt and return the line the player typed, like input."""

type Writer = Callable[[str], None]
"""Show one block of text, like print."""

_VERBS: dict[Phase, str] = {
    Phase.CHOOSE_TRUMP: "choose trump",
    Phase.BID: "bid",
    Phase.PLAY: "play",
}
"""What the seat to act does in each phase, for the status line."""


def _seat_label(seat: int, you: int) -> str:
    """Return a table row's seat label: "2", or "1 (you)" for the player's seat."""
    return f"{seat} (you)" if seat == you else str(seat)


def _played_by(trick: Trick, num_players: int, you: int) -> str:
    """Return a trick's cards with who played each, as "B3 (seat 0), W1 (you)"."""
    played = []
    for i, card in enumerate(trick.cards):
        seat = (trick.leader + i) % num_players
        who = "you" if seat == you else f"seat {seat}"
        played.append(f"{card_str(card)} ({who})")
    return ", ".join(played)


def _hand_key(card: int) -> tuple[int, int]:
    """Return a card's sort key for sorted_hand."""
    if is_jester(card):
        return (0, card)
    if is_wizard(card):
        return (len(Suit) + 1, card)
    suit = suit_of(card)
    assert suit is not None  # Only Wizards and Jesters have no suit.
    return (suit.value + 1, rank_of(card))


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
    return tuple(sorted(hand, key=_hand_key))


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
    n, you = info.num_players, info.seat
    turned_up = "none" if info.turned_up is None else card_str(info.turned_up)
    if info.phase == Phase.CHOOSE_TRUMP:
        trump = "dealer to choose"
    else:
        trump = "none" if info.trump is None else info.trump.name.title()
    out = [
        f"Round {info.round_number} of {num_rounds(n)} | Dealer: seat {info.dealer}"
        f" | Turned up: {turned_up} | Trump: {trump}",
        "",
        f"{'':2}{'Seat':<9}{'Bid':>3}{'Won':>5}{'Score':>7}",
    ]
    for seat in range(n):
        marker = ">" if seat == info.to_act else ""
        bid = info.bids[seat]
        out.append(
            f"{marker:2}{_seat_label(seat, you):<9}{'-' if bid is None else bid:>3}"
            f"{info.tricks_won[seat]:>5}{info.scores[seat]:>7}"
        )
    out.append("")
    if info.phase == Phase.PLAY:
        assert info.current_trick is not None  # A trick is always in progress in PLAY.
        played = _played_by(info.current_trick, n, you)
        out.append(f"Trick: {played or 'no cards yet'}")
    hand = " ".join(card_str(card) for card in sorted_hand(info.hand))
    out.append(f"Your hand: {hand or 'empty'}")
    if info.phase == Phase.FINISHED:
        out.append("Game over.")
    elif info.to_act == you:
        out.append(f"Your turn to {_VERBS[info.phase]}.")
    else:
        out.append(f"Waiting for seat {info.to_act} to {_VERBS[info.phase]}.")
    return "\n".join(out)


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
    winner = trick_winner(trick.cards, trick.leader, trump)
    who = "You win" if winner == you else f"Seat {winner} wins"
    return f"{who} the trick: {_played_by(trick, num_players, you)}"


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
    out = [
        f"Round {round_number} results",
        f"{'':2}{'Seat':<9}{'Bid':>3}{'Won':>5}{'Points':>8}{'Total':>7}",
    ]
    for seat, row in enumerate(zip(bids, tricks_won, points, totals, strict=True)):
        bid, won, scored, total = row
        out.append(f"{'':2}{_seat_label(seat, you):<9}{bid:>3}{won:>5}{scored:>8}{total:>7}")
    return "\n".join(out)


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
    out = ["Final standings"]
    for seat in sorted(range(len(scores)), key=lambda seat: (-scores[seat], seat)):
        place = 1 + sum(score > scores[seat] for score in scores)
        label = f"seat {seat} (you)" if seat == you else f"seat {seat}"
        out.append(f"{place:>3}. {label:<12}{scores[seat]:>6}")
    return "\n".join(out)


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
    word = text.strip()
    match phase:
        case Phase.CHOOSE_TRUMP:
            for suit in Suit:
                if word.lower() in (suit.name.lower(), suit.name[0].lower()):
                    return ChooseTrump(suit)
            raise ValueError(f"Not a suit: {word!r}")
        case Phase.BID:
            if word.isascii() and word.isdigit():
                return PlaceBid(int(word))
            raise ValueError(f"Not a bid: {word!r}")
        case Phase.PLAY:
            return PlayCard(parse_card(word.upper()))
        case _:
            raise ValueError("No one acts once the game is in the FINISHED phase.")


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
    if info.phase == Phase.FINISHED:
        raise ValueError("No one acts once the game is in the FINISHED phase.")
    if info.to_act != info.seat:
        raise ValueError(f"It is seat {info.to_act}'s turn, not seat {info.seat}'s.")

    match info.phase:
        case Phase.CHOOSE_TRUMP:
            prompt, kind = "Choose trump (red, blue, green, yellow): ", "suit"
        case Phase.BID:
            prompt, kind = f"Your bid (0-{info.round_number}): ", "bid"
        case _:
            playable = sorted_hand(
                [action.card for action in legal if isinstance(action, PlayCard)]
            )
            prompt = f"Your card ({', '.join(card_str(card) for card in playable)}): "
            kind = "card"

    while True:
        text = read(prompt)
        try:
            action = parse_action(text, info.phase)
        except ValueError:
            write(f"Not a valid {kind}: {text.strip()!r}.")
            continue
        if action in legal:
            return action
        write(_why_illegal(info, action))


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
    state = new_game(num_players, seed)
    if not 0 <= human_seat < num_players:
        raise ValueError(f"Invalid seat for {num_players} players: {human_seat}")
    rng = random.Random(seed)

    while not is_terminal(state):
        seat = state.to_act
        assert seat is not None  # Someone always acts before the game is finished.
        legal = legal_actions(state)
        if seat == human_seat:
            info = information_state(state, seat)
            write(render_table(info))
            action = prompt_action(info, legal, read, write)
        else:
            action = rng.choice(legal)
            write(_announce(seat, action))
        after = apply(state, action)
        if isinstance(action, PlayCard):
            _report_trick(state, after, action.card, human_seat, write)
        state = after

    write(render_table(information_state(state, human_seat)))
    write(render_standings(state.scores, human_seat))
    return returns(state)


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
    parser = argparse.ArgumentParser(
        prog="alphaansage",
        description="Play Wizard in the terminal against random opponents.",
    )
    parser.add_argument(
        "-p",
        "--players",
        type=int,
        choices=range(MIN_PLAYERS, MAX_PLAYERS + 1),
        default=DEFAULT_PLAYERS,
        help=f"number of players (default {DEFAULT_PLAYERS})",
    )
    parser.add_argument(
        "-s", "--seat", type=int, default=0, help="your seat, counted from 0 (default 0)"
    )
    parser.add_argument("--seed", type=int, help="game seed (default: random)")
    args = parser.parse_args(argv)
    if not 0 <= args.seat < args.players:
        parser.error(f"--seat must be from 0 to {args.players - 1} for {args.players} players")

    seed: int = args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    print(f"Seed: {seed}")
    try:
        play_game(args.players, args.seat, seed, read=input, write=_show)
    except EOFError:
        print("\nInput ended, so the game was abandoned.")
        return 1
    except KeyboardInterrupt:
        print("\nGame abandoned.")
        return 130
    return 0


def _why_illegal(info: InformationState, action: Action) -> str:
    """Return the message for a well-formed action that is not legal; see prompt_action."""
    if isinstance(action, PlaceBid):
        return f"You can bid from 0 to {info.round_number}, not {action.tricks}."
    # Every suit is a legal trump choice, so only a card is left.
    assert isinstance(action, PlayCard)
    if action.card not in info.hand:
        return f"You do not hold {card_str(action.card)}."
    return f"You must follow suit, so you cannot play {card_str(action.card)}."


def _announce(seat: int, action: Action) -> str:
    """Return the line that reports another seat's action; see play_game."""
    match action:
        case ChooseTrump(suit):
            return f"Seat {seat} chooses {suit.name.title()} as trump."
        case PlaceBid(tricks):
            return f"Seat {seat} bids {tricks}."
        case _:
            assert isinstance(action, PlayCard)
            return f"Seat {seat} plays {card_str(action.card)}."


def _report_trick(before: GameState, after: GameState, card: int, you: int, write: Writer) -> None:
    """Write the trick result, and the round summary, if card completed a trick.

    apply deals the next round as soon as one ends, so the completed trick
    and the round's tricks are rebuilt from the state before the card.
    """
    n = before.num_players
    assert before.current_trick is not None  # A trick is always in progress in PLAY.
    if len(before.current_trick.cards) + 1 < n:
        return
    trick = Trick(leader=before.current_trick.leader, cards=(*before.current_trick.cards, card))
    write(render_trick_result(trick, before.trump, n, you))
    if len(before.trick_history) + 1 < before.round_number:
        return

    tricks_won = list(before.tricks_won)
    tricks_won[trick_winner(trick.cards, trick.leader, before.trump)] += 1
    bids = [bid for bid in before.bids if bid is not None]
    assert len(bids) == n  # Every seat bids before play starts.
    write(
        render_round_summary(
            before.round_number,
            bids,
            tricks_won,
            after.round_scores[before.round_number - 1],
            after.scores,
            you,
        )
    )


def _show(text: str) -> None:
    """Print a block of text, with a blank line before a block of several lines."""
    if "\n" in text:
        print()
    print(text)
